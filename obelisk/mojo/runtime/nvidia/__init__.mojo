"""Building blocks of the kernels emitted for NVIDIA GPUs.

- `events`: signal and wait on Events, the counters that order Tasks across SMs.
- `tiles`: which Task computes which tile, and which thread holds which element of it.
- `gather`, `attention`, `argmax`, `top_k`: whole kernels for the ops that are not a GEMM. Any GPU with
  32-wide warps can run them, except attention on tensor cores.
- `cache_products`: the matrix products of attention, on the tensor cores of Hopper.
- `few_rows`: matrix products in plain arithmetic, for so few rows that tensor cores do not pay.
- `mxfp4`: how weights of 4 bits are decoded.
- `mxfp4_products`: matrix products with few rows and such weights, on the tensor cores of Hopper.
- `row_groups`: which rows of a product read the same matrix.
- `launch`: host code that fills the tables of descriptors and addresses that Tasks read.
- `registers`: the registers that a kernel is launched with, and how to keep few of them occupied.
- `tensor_memory`: matrix products on Blackwell, and who reads which element of them.
- `records`: when each Task went through its stages, for megakernels emitted with `profile`.

The loops of GEMMs are not here: they depend on the graph, so `compiler/mkgen` emits them.
"""

from .aligned import load_aligned, store_aligned

from .argmax import argmax_rows, argmax_rows_merge, argmax_rows_split

from .attention import (
    attention_floats_on_tensor_cores,
    decode_attention,
    decode_attention_merge,
    decode_attention_split,
    describe_cache,
)

from .cache_products import CACHE_ROWS, CacheProducts, split_weights

from .events import (
    dim_trigger_count,
    event_signal_release,
    event_signal_release_add,
    event_wait_acquire,
    fence_new_mbarriers,
    wait_store_read,
    wait_store_visible,
)

from .few_rows import (
    LHS_COLUMNS,
    SUM_COLUMNS,
    FewRowSums,
    few_row_sum,
    lhs_column,
    lhs_offset,
    lhs_vecs_per_thread,
    load_lhs_factor,
    total_of_shares,
)

from .gather import gather_rows

from .launch import (
    DESCRIPTOR_BYTES,
    LaunchState,
    device_address,
    event_counters,
    pointer_at,
    tensor_bytes,
)

from .mxfp4_products import Mxfp4Products

from .row_groups import PageCursor, RowGroups

from .registers import (
    MAX_REGISTERS_METADATA,
    read_num_sms,
    read_sm_id,
    read_thread_id,
)

from .records import RecordField, TaskRecorder, WaitTimer, record_words

from .top_k import top_k_softmax_rows

from .tiles import (
    half_row_offset,
    row_sum_lane,
    summed_row,
    share_row_sum,
    grouped_task_coord,
    wgmma_fragment_coord,
)

from .tensor_memory import (
    LOAD_COLUMNS,
    allocate_tensor_memory,
    cells_per_load,
    free_tensor_memory,
    full_row_sum,
    lhs_step_offset,
    load_product,
    multiply_pages,
    product_coord,
    rhs_step_offset,
    multiply_swapped_pages,
    row_sum_of_cells,
    shared_row_offset,
    store_swapped_product,
    swapped_atom,
    swapped_panel,
    swapped_swizzle,
    threads_per_row,
)
