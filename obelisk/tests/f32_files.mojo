"""Exchanges float32 arrays with Python, as files of raw numbers."""

from std.pathlib import Path


def read_f32(file: String) raises -> List[Float32]:
    var bytes = Path(file).read_bytes()
    var values = List[Float32](length=len(bytes) // 4, fill=0.0)
    var data = bytes.unsafe_ptr().unsafe_bitcast[Float32]()
    for i in range(len(values)):
        values[i] = data[unsafe_offset=i]
    return values^


def write_f32(file: String, values: List[Float32]) raises:
    var data = values.unsafe_ptr().unsafe_bitcast[UInt8]()
    with open(file, "w") as f:
        f.write_bytes(Span(unsafe_ptr=data, length=4 * len(values)))
