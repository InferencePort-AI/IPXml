"""Generate a split ONNX fixture with a real external tensor sidecar."""
from pathlib import Path
from struct import pack
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workload"))
from generate_model import integer, message, node, value_info

def model(graph):
    return integer(1, 8) + message(2, "IPXml fixture") + message(7, graph) + message(8, integer(2, 13))

def external_tensor(name):
    location = message(1, "location") + message(2, "weights.bin")
    return (integer(1, 3) + integer(1, 1) + integer(2, 1) + message(8, name)
            + message(13, location) + integer(14, 1))

def generate(root):
    encoder = root / "encoder"
    head = root / "head"
    encoder.mkdir(parents=True, exist_ok=True)
    head.mkdir(parents=True, exist_ok=True)
    (encoder / "weights.bin").write_bytes(pack("<fff", 0.5, 2.0, 1.0))
    graph = (message(1, node(["features", "weights"], "weighted", "MatMul"))
             + message(2, "encoder") + message(5, external_tensor("weights"))
             + message(11, value_info("features", [1, 3]))
             + message(12, value_info("weighted", [1, 1])))
    (encoder / "model.onnx").write_bytes(model(graph))
    graph = (message(1, node(["weighted", "bias"], "minutes", "Add"))
             + message(2, "head") + message(11, value_info("weighted", [1, 1]))
             + message(11, value_info("bias", [1]))
             + message(12, value_info("minutes", [1, 1])))
    (head / "model.onnx").write_bytes(model(graph))

if __name__ == "__main__":
    generate(Path(sys.argv[1]))
