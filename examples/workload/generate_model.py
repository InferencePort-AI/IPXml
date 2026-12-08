"""Generate the deterministic demo ONNX graph without third-party dependencies."""
from pathlib import Path
from struct import pack


def varint(value):
    result = bytearray()
    while value >= 128:
        result.append((value & 127) | 128)
        value >>= 7
    result.append(value)
    return bytes(result)


def integer(field, value):
    return varint(field * 8) + varint(value)


def message(field, value):
    if isinstance(value, str):
        value = value.encode()
    return varint(field * 8 + 2) + varint(len(value)) + value


def node(inputs, output, op):
    return b"".join(message(1, i) for i in inputs) + message(2, output) + message(4, op)


def tensor(name, dims, values):
    return (b"".join(integer(1, d) for d in dims) + integer(2, 1)
            + message(8, name) + message(9, pack("<" + "f" * len(values), *values)))


def value_info(name, dims):
    shape = b"".join(message(1, integer(1, d)) for d in dims)
    return message(1, name) + message(2, message(1, integer(1, 1) + message(2, shape)))


def model_bytes():
    graph = (message(1, node(["features", "weights"], "weighted", "MatMul"))
             + message(1, node(["weighted", "bias"], "minutes", "Add"))
             + message(2, "support_workload")
             + message(5, tensor("weights", [3, 1], [0.5, 2.0, 1.0]))
             + message(5, tensor("bias", [1], [5.0]))
             + message(11, value_info("features", [1, 3]))
             + message(12, value_info("minutes", [1, 1])))
    return integer(1, 8) + message(2, "IPXml example") + message(7, graph) + message(8, integer(2, 13))


if __name__ == "__main__":
    Path(__file__).with_name("workload.onnx").write_bytes(model_bytes())
