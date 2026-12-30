# Front End

The front end is the part of Obelisk that a user writes models in.
Its only job is to turn a model into a graph of whole-tensor operations, which the [compiler](../compiler/Pipeline.md) takes from there.

## What a front end must do

A compiler needs the whole computation in front of it before it can fuse operations or plan memory.
A Python program does not look like that.
It is a sequence of calls, spread over classes and loops, and each call normally computes its result at once.

So a front end must

1. **capture** the computation without running it,
2. **know the type** of every value: shape, element type and device,
3. **separate** what changes from run to run from what stays the same,
4. **report mistakes** where the user made them, in the line that adds a wrong operation and not three levels further down.

There are two ways to capture.
One can take an existing program, for example in PyTorch, and extract a graph from it.
This reaches existing models, but the front end then has to understand every operation and every use of Python that appears in them.
The other way is to offer a small library of our own, in which only things can be written that the compiler understands.

Obelisk takes the second way.
The set of operations is small, and we want control over what each one means, down to the points where values are rounded.

## Modules

A model is built from **modules**.
A module declares its parameters and computes a result from its inputs:

```python
from obelisk.nn import Linear, Module, RMSNorm
from obelisk.tensor import Tensor


class Project(Module[[Tensor], Tensor]):
    def __init__(self, dim: int, out: int) -> None:
        self.norm = RMSNorm(dim)
        self.proj = Linear(dim, out)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(self.norm(x))
```

This looks like PyTorch, with one difference that matters.
A `Tensor` here never holds numbers.
It is either the *declaration* of a parameter ("there will be a weight of shape `[2048, 6144]`"), or a *symbol* for the result of an operation in a graph that is being built.

Generic building blocks, such as linear layers and normalizations, live in `obelisk.nn`.
Complete models, such as Qwen3, Qwen3.5, Llama 3, GPT-OSS and Dory 2.0, live in `obelisk.pipelines.architectures`.
Many models are the same decoder with other sizes and small variations, so what they share is written once, and an architecture only says what differs: Qwen3 normalizes the heads of queries and keys, Llama 3.2 slows down some of the rotations that encode positions, and Qwen3.5 has a recurrence instead of attention in most layers.

Dory 2.0 runs the layers in its middle several times.
In the graph these **loops** are written out: the same modules are called once per loop, so they share their weights, and every call gets KV caches and states of its own.
What a layer does differently in each loop depends only on the number of the loop, so it is computed when the weights are loaded and not in every step.
The number of loops is therefore fixed when the model is compiled.

A parameter may have another dtype than the rest of the model. GPT-OSS declares the weights of its experts as `DType.mxfp4`, with 4 bits per element. Only a product can read these, and `obelisk.mxfp4.pack` brings those of a checkpoint into the form that kernels read.

## Tracing

**Tracing** means running `forward` once with symbols instead of numbers.
Every operation that is called adds one node to a graph and returns a symbol for its result:

```python
from obelisk.graph import TensorType

model = Project(2048, 6144)
x_type = TensorType(model.dtype, ["B", 2048], model.device)
graph = model.trace(x_type, name="project")
```

Python runs as usual, and only the tensor operations are recorded.
A loop over 28 layers leaves 28 copies of a layer in the graph, and no loop.
An `if` on a hyperparameter leaves the branch that was taken.
What is not possible is an `if` on the *contents* of a tensor, since there are none yet.

This is a limit, but also the reason why everything after it is simple.
The graph has no control flow, so each value is defined exactly once, before it is used.

The operations check their inputs immediately.
Multiplying `[B, 2048]` by `[4096, 6144]` fails in the line that says so.

## What the graph looks like

The traced graph contains no modules, only operations.
One of the first passes also writes the norm, `mkg.rms_norm`, out in the smaller operations that define it. The graph is then (value names and types shortened):

```mlir
mkg.graph @project {
  ^entry(x: <[B, 2048], bf16>, g: <[2048], bf16>, w: <[2048, 6144], bf16>):
    xf   = mkg.cast (x) : (<[B, 2048], bf16>) -> (<[B, 2048], f32>);
    sq   = mkg.mul (xf, xf) : <[B, 2048], f32>;
    ss   = mkg.reduce <add> (sq) dims [1] : (<[B, 2048], f32>) -> (<[B], f32>);
    ...                                        // r = 1 / sqrt(ss / 2048 + eps), one value per row
    xr   = mkg.mul (xf, r_b) : <[B, 2048], f32>;
    xn   = mkg.cast (xr) : (<[B, 2048], f32>) -> (<[B, 2048], bf16>);
    xg   = mkg.mul (xn, g_b) : <[B, 2048], bf16>;
    y    = mkg.matmul (xg, w) : (<[B, 2048], bf16>, <[2048, 6144], bf16>) -> (<[B, 6144], bf16>);
    mkg.output (y)
}
```

`r_b` and `g_b` are `r` and `g`, repeated to the shape `[B, 2048]` by explicit broadcasts.

If the norm stayed whole, every pass would need to know what it means, and a normalization that differs a little would need a new operation.
Written out, the compiler sees that it is a sum along rows, a function of one value per row, and two products, and it already knows how to handle each of them.
Only one pass runs before the norm is written out. It fuses attention with the steps in front of it. The attention kernel has a place for exactly this norm, and the pass would otherwise have to recognize it in the smaller operations.

A few operations stay whole: looking up rows of an embedding, attention over a cache, and the search for the largest value.
They address memory in ways that the smaller operations cannot express.

Attention itself is kept small. Splitting queries, keys and values into heads, normalizing and rotating them, and appending to the cache are operations of their own, so a model shows every step:

```python
q = F.rope(q_norm(q), cos, sin, pos, out_dtype=dtype)
k = F.rope(k_norm(k), cos, sin, pos, out_dtype=dtype)
y = F.attention(q, F.cache_append(k_cache, k, pos), F.cache_append(v_cache, v, pos), pos)
```

The reshapes are left out here. The compiler fuses all of this into one operation again, because the steps before attention touch a single token.
It knows only this sequence of steps, with or without the norms, and refuses any other with an error.
Two options change what a query attends to: `sliding_window` limits it to the last tokens, and `sinks` give every head one more score whose value is zero, so that it can attend to nothing in particular.

## Symbolic dimensions

The first dimension of `x` is `"B"`, a name instead of a number.
A **symbolic dimension** is a size that is fixed for one run but unknown to the compiler.

Three rules give the names a meaning:

- **Same name, same size.** Two tensors with a dimension `B` can be added. A `B` and a `C` cannot, even if both turn out to be 4.
- **Every name must appear in the type of an input.** The size is then read off when the program is started, and never has to be computed.
- **What the compiler proves, it proves for every size.** If the program is accepted, it is correct for `B = 1` and for `B = 300`.

Why not always leave the batch size open?
Because knowing it is worth something.
With `B = 1` there are few Tasks, and the compiler can divide them further to keep all SMs busy (see [mkgen](../compiler/05-mkgen/mkgen.md)).
With an unknown `B` it cannot tell how many Tasks there are.
So today we compile one program per batch size where speed matters, and use a symbol where flexibility does.

The dimensions of weights are always numbers.

## Weights are inputs

A trained model is a program and several gigabytes of numbers.
The graph contains only the program.
Each parameter becomes an *input* of the graph, next to `x`:

```text
project(x, norm_weight, proj_weight) -> y
```

This has several advantages:

- **Compiling needs no checkpoint.** The compiler runs on a laptop, for a model that would not fit into its memory.
- **One program serves all checkpoints** of the same shape.
- **The graph stays small and pure.** It is a function of its inputs, with nothing hidden.

The front end remembers which inputs are parameters.
The compiler needs to know this, as we will see now.

## Derived weights

Look at the end of the graph above.
The normalized input is multiplied by a gain `g`, and then by the matrix `w`:

```text
y = (x_n * g) @ w
```

Both `g` and `w` are parameters.
Since `(x_n * g) @ w = x_n @ (g * w)` for real numbers, the gain can be multiplied into the rows of `w` once, when the model is loaded, instead of into `x_n` on every run.
More important than the saved multiplication is what happens to the matrix product.
Its left input is now one step closer to being a plain tensor in HBM, which the copy engine can load directly for the tensor cores.
A second rewrite moves the scale `r` past the product as well, and then the input is `x` itself.

The compiler performs these rewrites and divides the graph in two:

```mlir
mkg.graph @project_init {               // runs once, when the weights are loaded
  ^entry(g: <[2048], bf16>, w: <[2048, 6144], bf16>):
    g_b = mkg.broadcast (g) dims [0] : (<[2048], bf16>) -> (<[2048, 6144], bf16>);
    w2  = mkg.mul (w, g_b) : <[2048, 6144], bf16>;
    mkg.output (w2)
}

mkg.graph @project {                    // runs every time
  ^entry(x: <[B, 2048], bf16>, w2: <[2048, 6144], bf16>):
    ...                                 // r, from x
    acc = mkg.matmul (x, w2) : (<[B, 2048], bf16>, <[2048, 6144], bf16>) -> (<[B, 6144], f32>);
    ys  = mkg.mul (acc, r_b) : <[B, 6144], f32>;
    y   = mkg.cast (ys) : (<[B, 6144], f32>) -> (<[B, 6144], bf16>);
    mkg.output (y)
}
```

`w2` is a **derived weight**.
It is an input of the main graph like any other, but the user does not provide it: the init graph computes it from `g` and `w`.
The user loads the weights that the checkpoint contains, and does not notice the difference.

Both rewrites change how the results round, so each has a switch.
They are on by default, except that the scale is not moved if the scaled values are rounded to `f16` on the way to the product: without the scale, they could overflow its small range.
The mathematics is in [AlgebraicRewrites](../compiler/01-mkg/AlgebraicRewrites.md).

## State

Generating text needs a memory of earlier tokens, the **KV cache**.
Values in the graph never change, so how can a cache be updated?

The caches are inputs of the graph, and one operation, `cache_append`, is allowed to write into them.
It returns the cache with the new row, and attention reads that.
To keep everything else pure, the exception is narrow: a cache must be an input of the graph, and no other operation may use it.
Nobody can then observe the difference between the old and the new contents within a run.
The position at which to write is an ordinary input.

## What the front end hands over

At the end there is a verified graph, and for each of its inputs a name and the information whether it is a parameter.
After compilation, every buffer of the program has one of five roles:

| Role    | Who fills it     | When              | Example              |
| ------- | ---------------- | ----------------- | -------------------- |
| input   | the caller       | every run         | token ids            |
| weight  | the caller       | once              | an output projection |
| derived | the init graph   | once              | gain times matrix    |
| state   | the program      | updated every run | KV cache             |
| output  | the program      | every run         | the next token       |

For a decode step of Qwen3-1.7B these are 4 inputs, 113 weights, 85 derived weights, 56 caches and 1 output.

From here on, the compiler knows nothing about Python or modules.
A different front end, in another language or one that imports existing models, would only have to build the same graph.
