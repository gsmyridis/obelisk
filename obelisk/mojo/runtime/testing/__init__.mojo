"""What tests of kernels use: correct answers, a comparison, and checks of the PTX.

- `reference`: the kernels as plain loops on the CPU.
- `compare`: decides whether a kernel's result is close enough to its reference.
- `ptx`: checks that a kernel compiled to the instructions it should. Needs no GPU.
"""

from .compare import assert_rows_close, sample_rows
from .ptx import audit_ptx
from .reference import (
    fill_rope_tables,
    reference_argmax_rows,
    reference_decode_attn,
    reference_gather_rows,
    reference_matmul_row,
    reference_mxfp4_row,
    reference_top_k_indices,
    reference_top_k_probs,
)
