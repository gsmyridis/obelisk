"""CPU references and PTX checks."""

from .ptx import audit_ptx, count_substring
from .reference import (
    assert_rows_close,
    fill_rope_tables,
    reference_argmax_rows,
    reference_decode_attn,
    reference_gather_rows,
    reference_matmul_row,
    sample_rows,
)
