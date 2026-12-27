"""Building blocks of the kernels emitted for NVIDIA Hopper (`sm_90a`).

- `events`: signal and wait on Events, the counters that order Tasks across SMs.
- `tiles`: which Task computes which tile, and which thread holds which element of it.
- `gather`, `attention`, `argmax`: whole kernels for the ops that are not a GEMM. They use no
  Hopper instruction, so any GPU with 32-wide warps can run them.
- `launch`: host code that fills the tables of descriptors and addresses that Tasks read.
- `registers`: the registers that a kernel is launched with, and how to keep few of them occupied.
- `records`: when each Task went through its stages, for megakernels emitted with `profile`.

GEMMs are not here: their loops depend on the graph, so `compiler/mkgen` emits them.
"""

from .aligned import load_aligned, store_aligned

from .argmax import argmax_rows, argmax_rows_merge, argmax_rows_split

from .attention import (
    decode_attention,
    decode_attention_merge,
    decode_attention_split,
)

from .events import (
    dim_trigger_count,
    event_signal_release,
    event_signal_release_add,
    event_wait_acquire,
    wait_store_read,
    wait_store_visible,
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

from .registers import (
    MAX_REGISTERS_METADATA,
    read_num_sms,
    read_sm_id,
    read_thread_id,
)

from .records import RecordField, TaskRecorder, WaitTimer, record_words

from .tiles import (
    half_row_offset,
    row_sum_lane,
    summed_row,
    share_row_sum,
    grouped_task_coord,
    wgmma_fragment_coord,
)
