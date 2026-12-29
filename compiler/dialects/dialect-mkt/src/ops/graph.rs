//! The ops of a megakernel graph: `mkt.graph`, `mkt.alloca` and `mkt.tasks`.

use pliron::{
    basic_block::BasicBlock,
    builtin::{
        attributes::IdentifierAttr,
        op_interfaces::{
            IsolatedFromAboveInterface, NOpdsInterface, NResultsInterface, NoTerminatorInterface,
            OneRegionInterface, OneResultInterface, SingleBlockRegionInterface, SymbolOpInterface,
        },
    },
    common_traits::Verify,
    context::{Context, Ptr},
    derive::pliron_op,
    ident,
    identifier::Identifier,
    input_err_noloc,
    linked_list::ContainsLinkedList,
    op::Op,
    operation::Operation,
    result::Result,
    r#type::{TypeHandle, Typed, TypedHandle},
    value::Value,
    verify_err,
};
use thiserror::Error;

use crate::{
    attributes::{BoundExpr, GridBoundsAttr, NumInputsAttr},
    ops::{control::YieldOp, isolation::verify_isolated},
    types::{CoordType, HbmBufferType},
};

// =======================================================================
// Errors
// =======================================================================

/// Structural errors of `mkt.graph` and `mkt.tasks`.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum GraphOpErr {
    #[error("mkt.graph entry block argument {index} must have type mkt.gbuffer")]
    NonBufferGraphArg { index: usize },
    #[error("mkt.graph does not say how many of its arguments are inputs")]
    MissingNumInputs,
    #[error("mkt.graph has {inputs} inputs but only {args} arguments")]
    TooManyInputs { inputs: usize, args: usize },
    #[error("mkt.tasks is missing its grid")]
    MissingTaskGrid,
    #[error("mkt.tasks grid rank ({grid}) + operands ({operands}) != body args ({args})")]
    TaskBodyArgCountMismatch {
        grid: usize,
        operands: usize,
        args: usize,
    },
    #[error("mkt.tasks body arg {index} has unexpected type")]
    TaskBodyArgTypeMismatch { index: usize },
    #[error("mkt.tasks body must end in mkt.yield ()")]
    TaskMissingUnitYield,
}

// =======================================================================
// GraphOp (`mkt.graph`)
// =======================================================================

/// The program of one megakernel.
///
/// The arguments of its only block are the buffers that the caller provides: first the inputs of
/// the graph, as many as `inputs` says, then its outputs. The two differ in who writes them. The
/// caller fills an input, which Tasks may only read or update in place, and Tasks have to fill an
/// output, which holds garbage before. The block holds `mkt.alloca`, `mkt.events` and `mkt.tasks` ops.
/// Every SM runs its Tasks of one `mkt.tasks` after those of the previous one.
///
/// ```text
/// mkt.graph @mlp <inputs = 3>
/// {
///   ^entry(x: mkt.gbuffer <[B, 512], f16, gpu:0>, ..., y: mkt.gbuffer <[B, 512], f16, gpu:0>):
///     h = mkt.alloca : mkt.gbuffer <[B, 512], f16, gpu:0>;
///     ev = mkt.events <trigger = [uniform(1), uniform(1)]> : mkt.events <[cdiv(B, 128), 4]>;
///     mkt.tasks @task_0 (x, w1, h, ev) <grid = [cdiv(B, 128), 4]> { ... };
///     mkt.tasks @task_1 (h, ev, w2, y) <grid = [cdiv(B, 128), 4]> { ... }
/// }
/// ```
#[pliron_op(
    name = "mkt.graph",
    format = "`@` attr($builtin_sym_name, $IdentifierAttr) ` <inputs = ` attr($num_inputs, $NumInputsAttr) `> ` region($0)",
    attributes = (num_inputs: NumInputsAttr),
    interfaces = [
        OneRegionInterface,
        SingleBlockRegionInterface,
        NoTerminatorInterface,
        SymbolOpInterface,
        IsolatedFromAboveInterface,
        NOpdsInterface<0>,
        NResultsInterface<0>,
    ],
)]
#[derive(Debug)]
pub struct GraphOp;

impl GraphOp {
    /// Creates an empty graph that takes buffers of the types `inputs` and `outputs`.
    ///
    /// # Errors
    ///
    /// Returns an error if one of the types is not an [`HbmBufferType`].
    pub fn new(
        ctx: &mut Context,
        name: Identifier,
        inputs: Vec<TypeHandle>,
        outputs: Vec<TypeHandle>,
    ) -> Result<Self> {
        let num_inputs = inputs.len();
        let buffer_types = [inputs, outputs].concat();
        if let Some(index) = first_non_buffer(ctx, &buffer_types) {
            return input_err_noloc!(GraphOpErr::NonBufferGraphArg { index });
        }
        let op = Operation::new(ctx, Self::get_concrete_op_info(), vec![], vec![], vec![], 1);
        let graph = Self { op };
        graph.set_symbol_name(ctx, name);
        graph.set_attr_num_inputs(ctx, NumInputsAttr::new(num_inputs));

        let entry = BasicBlock::new(ctx, Some(ident!("entry")), buffer_types);
        entry.insert_at_front(graph.get_region(ctx), ctx);
        Ok(graph)
    }

    /// The block that holds the buffers, Events and Tasks.
    pub fn get_entry_block(&self, ctx: &Context) -> Ptr<BasicBlock> {
        self.get_body(ctx, 0)
    }

    /// The buffers that the caller fills.
    pub fn inputs(&self, ctx: &Context) -> Vec<Value> {
        let entry = self.get_entry_block(ctx).deref(ctx);
        entry.arguments().take(self.num_inputs(ctx)).collect()
    }

    /// The buffers that the graph fills for the caller.
    pub fn outputs(&self, ctx: &Context) -> Vec<Value> {
        let entry = self.get_entry_block(ctx).deref(ctx);
        entry.arguments().skip(self.num_inputs(ctx)).collect()
    }

    fn num_inputs(&self, ctx: &Context) -> usize {
        let num_inputs = self.get_attr_num_inputs(ctx);
        num_inputs.expect("verified GraphOp has inputs").count()
    }
}

impl Verify for GraphOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let args = arg_types(ctx, self.get_entry_block(ctx));
        let Some(inputs) = self.get_attr_num_inputs(ctx).map(|attr| attr.count()) else {
            return verify_err!(self.loc(ctx), GraphOpErr::MissingNumInputs);
        };
        if inputs > args.len() {
            let args = args.len();
            return verify_err!(self.loc(ctx), GraphOpErr::TooManyInputs { inputs, args });
        }
        if let Some(index) = first_non_buffer(ctx, &args) {
            return verify_err!(self.loc(ctx), GraphOpErr::NonBufferGraphArg { index });
        }
        verify_isolated(ctx, self.get_operation())
    }
}

fn first_non_buffer(ctx: &Context, types: &[TypeHandle]) -> Option<usize> {
    let is_buffer = |ty: &TypeHandle| ty.deref(ctx).is::<HbmBufferType>();
    types.iter().position(|ty| !is_buffer(ty))
}

pub(super) fn arg_types(ctx: &Context, block: Ptr<BasicBlock>) -> Vec<TypeHandle> {
    let block = block.deref(ctx);
    block.arguments().map(|arg| arg.get_type(ctx)).collect()
}

// =======================================================================
// AllocBufferOp (`mkt.alloca`)
// =======================================================================

/// Creates an HBM buffer for a tensor that one `mkt.tasks` writes and others read.
#[pliron_op(
    name = "mkt.alloca",
    format = "`: ` type($0)",
    results = (buf: HbmBufferType),
    interfaces = [NOpdsInterface<0>, OneResultInterface],
    verifier = "succ",
)]
#[derive(Debug)]
pub struct AllocBufferOp;

impl AllocBufferOp {
    /// Creates the op. The result has type `buffer_ty`.
    pub fn new(ctx: &mut Context, buffer_ty: TypedHandle<HbmBufferType>) -> Self {
        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![buffer_ty.into()], vec![], vec![], 0);
        Self { op }
    }
}

// =======================================================================
// TasksOp (`mkt.tasks`)
// =======================================================================

/// A grid of Tasks that all run the same body, each at its own grid coordinates.
///
/// The arguments of the body are one [`CoordType`] per grid axis, followed by one argument per
/// operand, which are HBM buffers and Events. In Stage A the body is one sequential program. In
/// Stage B it holds channels and roles, and a role is what runs sequentially.
///
/// `split_from` names the grid of Tasks that [`split_reductions`](mod@crate::passes::split_reductions)
/// replaced by this one and another. It is on both, the parts and the merges right after them.
#[pliron_op(
    name = "mkt.tasks",
    format = "`@` attr($builtin_sym_name, $IdentifierAttr) ` (` operands(CharSpace(`,`)) `) <grid = ` attr($grid, $GridBoundsAttr) `> ` opt_attr($split_from, $IdentifierAttr, label($split_from)) ` ` region($0)",
    attributes = (grid: GridBoundsAttr, split_from: IdentifierAttr),
    interfaces = [
        OneRegionInterface,
        SingleBlockRegionInterface,
        SymbolOpInterface,
        IsolatedFromAboveInterface,
        NResultsInterface<0>,
    ],
)]
#[derive(Debug)]
pub struct TasksOp;

impl TasksOp {
    /// Creates a grid of Tasks with an empty body.
    ///
    /// # Errors
    ///
    /// Returns an error if a bound of `grid` is not positive.
    pub fn new(
        ctx: &mut Context,
        name: Identifier,
        operands: Vec<Value>,
        grid: GridBoundsAttr,
    ) -> Result<Self> {
        grid.verify(ctx)?;
        let mut arg_tys: Vec<TypeHandle> = vec![CoordType::get(ctx).into(); grid.bounds().len()];
        arg_tys.extend(operands.iter().map(|v| v.get_type(ctx)));

        let info = Self::get_concrete_op_info();
        let op = Operation::new(ctx, info, vec![], operands, vec![], 1);
        let task = Self { op };
        task.set_symbol_name(ctx, name);
        task.set_attr_grid(ctx, grid);

        let body = BasicBlock::new(ctx, Some(ident!("body")), arg_tys);
        body.insert_at_front(task.get_region(ctx), ctx);
        Ok(task)
    }

    /// The number of Tasks along each axis of the grid.
    ///
    /// # Panics
    ///
    /// Panics if the op has no `grid`, which its verifier rejects.
    pub fn grid(&self, ctx: &Context) -> Vec<BoundExpr> {
        let grid = self.get_attr_grid(ctx);
        let grid = grid.expect("a verified TasksOp has a grid");
        grid.bounds().to_vec()
    }

    /// The block that each Task runs.
    pub fn get_body_block(&self, ctx: &Context) -> Ptr<BasicBlock> {
        self.get_body(ctx, 0)
    }
}

impl Verify for TasksOp {
    fn verify(&self, ctx: &Context) -> Result<()> {
        let loc = self.loc(ctx);
        let Some(grid) = self.get_attr_grid(ctx) else {
            return verify_err!(loc, GraphOpErr::MissingTaskGrid);
        };
        grid.verify(ctx)?;

        let body = self.get_body_block(ctx);
        let args = arg_types(ctx, body);
        let mut expected: Vec<TypeHandle> = vec![CoordType::get(ctx).into(); grid.bounds().len()];
        let op = self.get_operation().deref(ctx);
        expected.extend(op.operands().map(|v| v.get_type(ctx)));
        if args.len() != expected.len() {
            return verify_err!(
                loc,
                GraphOpErr::TaskBodyArgCountMismatch {
                    grid: grid.bounds().len(),
                    operands: op.get_num_operands(),
                    args: args.len(),
                }
            );
        }
        if let Some(index) = (0..args.len()).find(|&i| args[i] != expected[i]) {
            return verify_err!(loc, GraphOpErr::TaskBodyArgTypeMismatch { index });
        }

        let ends_in_unit_yield = body.deref(ctx).get_tail().is_some_and(|tail| {
            Operation::is_op::<YieldOp>(tail, ctx) && tail.deref(ctx).get_num_operands() == 0
        });
        if !ends_in_unit_yield {
            return verify_err!(loc, GraphOpErr::TaskMissingUnitYield);
        }

        verify_isolated(ctx, self.get_operation())
    }
}
