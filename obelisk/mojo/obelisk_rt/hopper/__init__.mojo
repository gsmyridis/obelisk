"""Building blocks of the kernels emitted for NVIDIA Hopper (`sm_90a`)."""

from .events import (
    dim_trigger_with_tail,
    event_signal_release,
    event_wait_acquire,
    wait_store_visible,
)
from .launch import (
    DESCRIPTOR_BYTES,
    PreparedLaunch,
    address_of,
    event_counters,
    slot_ptr,
    tensor_bytes,
)
from .structured import (
    gpu_argmax_rows,
    gpu_decode_attn,
    gpu_decode_attn_merge,
    gpu_decode_attn_split,
    gpu_gather_rows,
)
from .tiles import (
    half_row_offset,
    row_sum_lane,
    row_sum_row,
    share_row_sum,
    swizzle_grid_2d,
    wgmma_fragment_coord,
)
