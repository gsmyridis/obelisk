"""Compares the result of a kernel with its reference."""

from std.math import isfinite, sqrt


def sample_rows(num_rows: Int, max_samples: Int) -> List[Int]:
    """Up to `max_samples` evenly spaced row indices, the first and last row included.

    References are slow, so big results are checked on a sample. The last row is the one that a
    wrong tail tile breaks. `max_samples` is at least 2.
    """
    if num_rows <= max_samples:
        return [r for r in range(num_rows)]
    return [i * (num_rows - 1) // (max_samples - 1) for i in range(max_samples)]


def assert_rows_close(
    what: String, got: List[Float32], expected: List[Float32], n: Int, rows: List[Int], tol: Float32
) raises:
    """Fails on the first non-finite or out-of-tolerance element of the listed rows.

    The tolerance scales with the row's RMS: dot products cancel, so a purely
    relative bound would reject correct results near zero.

    Args:
        what: The name of the result, for the message.
        got: The kernel's result, in rows of `n`.
        expected: The reference, of the same shape.
        n: The length of a row.
        rows: The rows to compare.
        tol: The largest error, as a fraction of the RMS of the expected row.
    """
    for r in rows:
        var sq = Float32(0.0)
        for j in range(n):
            sq += expected[r * n + j] * expected[r * n + j]
        # The constant keeps a row of zeros from demanding an exact match.
        var bound = tol * sqrt(sq / Float32(n)) + Float32(1e-6)
        for j in range(n):
            var g = got[r * n + j]
            var e = expected[r * n + j]
            # Written so that NaN fails: every comparison with NaN is false.
            if not (isfinite(g) and abs(g - e) <= bound):
                raise Error(t"{what} mismatch at [{r}, {j}]: got {g}, expected {e}")
