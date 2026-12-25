# Runtimes

## Talking between SMs

SMs generally share only global memory. (This is not true for later capabilities where clusters of SMs can communicate with a different type of memory.)
For this reason, a producer task on SM:3 tells a consumer talk on SM:40 that data is ready by writing a value the consumer can read.
The usual tool is a **counter**: each producer atomically addsd 1 when it is done, and the consumer **polls** (reads it in a loop, often with a short `__nanosleep`) until it reaches the expected count.

This only works if the data writes are visible before the counter changes.

### Memory-Ordering

GPUs, like CPUs, can reorder memory operations, so the signal must use **memory-ordering semantics**:

- a **release** store or atomic guarantees that all earlier writes by that thread are visible before the signal;
- an **achquire** load guarantees that later reads see everything the releasing thread wrote before the signal;
- **relaxed** operations give no such guarantee, which makes them cheaper but correct only in special cases.

### Scopes

Scopes matter too. `.gpu` scope orders memory across one GPU; `.sys` scope also covers the CPU and other GPUs and is more expensive.
A signal is at least one round trip to L2, which is hundreds of cycles. A chain of signals costs that many times over.

![Communication between SMs](../assets/SMComm.png)

Every dependency in different runtimes is some version of these four steps.
The designs differ in how many such hops lie between a producer and its consumer, and in what the consumer does while it waits.
