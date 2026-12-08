"""Generate tiny ONNX graphs exercising native int64 and recurrent graph execution."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workload"))
from generate_model import integer, message, node

def info(name, dims, dtype):
    shape = b"".join(message(1, integer(1, d)) for d in dims)
    return message(1, name) + message(2, message(1, integer(1, dtype) + message(2, shape)))

def graph(path, op, inputs, output, dtype):
    g = (message(1, node([i[0] for i in inputs], output[0], op)) + message(2, path.stem)
         + b"".join(message(11, info(name, shape, dtype)) for name, shape in inputs)
         + message(12, info(output[0], output[1], dtype)))
    path.write_bytes(integer(1,8) + message(7,g) + message(8,integer(2,13)))

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
graph(root/"increment.onnx", "Add", [("x",[1,1]),("step",[1,1])], ("next",[1,1]), 7)
graph(root/"tokens.onnx", "Identity", [("tokens",[1,6])], ("ids",[1,6]), 7)
graph(root/"half.onnx", "Identity", [("x",[1,2])], ("y",[1,2]), 10)
