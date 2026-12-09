import json
from pathlib import Path
import tempfile
import unittest
from ipxml_repy import compile_recipe
from restructuredpython.plugins import PluginError

HEADER = 'model = onnx("batch.onnx")\n@inference\ndef predict(x: Tensor[float32, 1, 2]):\n'

class CompilerTests(unittest.TestCase):
    def test_pipeline(self):
        src = HEADER + '    h = model(x=x).y\n    return h |> scale(?, factor=2.0) |> relu\n'
        r = json.loads(compile_recipe(src))
        self.assertEqual(r["inputs"]["x"], {"type": "float32", "shape": [1, 2]})
        self.assertEqual(r["pipeline"][0]["op"], "infer")
        self.assertEqual(r["pipeline"][-1]["operations"][0]["op"], "relu")
        self.assertEqual(compile_recipe(src), compile_recipe(src))

    def test_graph_record(self):
        r = json.loads(compile_recipe(HEADER + '    r = infer(model(x=x), outputs=["y"])\n    return r.y\n'))
        self.assertEqual(len(r["pipeline"]), 1)

    def test_control(self):
        src = 'options(advanced=True)\n' + HEADER + (
            '    y = model(x=x).y\n'
            '    one = constant(dtype="int64", value=1)\n'
            '    n = constant(dtype="int64", value=0)\n'
            '    for i in range(3):\n'
            '        n = int_binary(n, one, operator="add")\n'
            '    if n == 3:\n'
            '        y = scale(y, factor=2)\n'
            '    return {"y": y, "n": n}\n')
        r = json.loads(compile_recipe(src))
        self.assertIn("repeat", [s["op"] for s in r["pipeline"]])
        self.assertIn("if", [s["op"] for s in r["pipeline"]])

    def test_reject(self):
        for body in ['    return __import__("os")\n',
                     '    return open("bad")\n',
                     '    return x.__class__\n',
                     '    return native("generate", model="x")\n',
                     '    return missing\n',
                     '    while True:\n        pass\n    return x\n']:
            with self.subTest(body=body), self.assertRaises(PluginError):
                compile_recipe(HEADER + body)

    def test_no_source_execution(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "marker"
            with self.assertRaises(PluginError):
                compile_recipe(f'open({str(p)!r}, "w").write("bad")\n' + HEADER + '    return x\n')
            self.assertFalse(p.exists())

    def test_traversal(self):
        with self.assertRaises(PluginError):
            compile_recipe(HEADER.replace("batch.onnx", "../secret.onnx") + '    return x\n')

    def test_parallel_and_explicit_lifetime(self):
        source = 'options(advanced=True)\na = onnx("batch.onnx")\nb = onnx("batch.onnx")\n@inference\ndef predict(x: Tensor[float32, 1, 2]):\n'
        source += '    r = parallel(left=a(x=x).y, right=b(x=x).y)\n'
        source += '    y = r.left + r.right\n    emit(y, name="combined")\n    drop(x)\n    return y\n'
        r = json.loads(compile_recipe(source))
        self.assertEqual(r["pipeline"][0]["op"], "parallel")
        self.assertEqual([g["model"] for g in r["pipeline"][0]["graphs"]], ["a", "b"])
        self.assertEqual(r["pipeline"][-1]["op"], "drop")

    def test_invalid_annotation(self):
        with self.assertRaises(PluginError):
            compile_recipe(HEADER.replace("Tensor[float32, 1, 2]", "Tensor[()]") + "    return x\n")

    def test_embedding_example(self):
        src = Path("examples/recipes/minilm.repy").read_text(encoding="utf-8")
        r = json.loads(compile_recipe(src))
        self.assertEqual(r["repository"]["id"], "sentence-transformers/all-MiniLM-L6-v2")
        self.assertEqual([x["op"] for x in r["pipeline"] if x["op"] != "copy"],
                         ["tokenize", "infer", "masked_mean", "transform"])

    def test_reserved_declaration_names(self):
        with self.assertRaises(PluginError):
            compile_recipe(HEADER.replace("model = onnx", "scale = onnx") + "    return x\n")
        with self.assertRaises(PluginError):
            compile_recipe(HEADER + "    scale = model(x=x).y\n    return scale\n")

    def test_oversized_recipe(self):
        from unittest.mock import patch
        with patch("ipxml_repy.compiler.json.dumps", return_value="x" * (1024 * 1024)):
            with self.assertRaises(PluginError):
                compile_recipe(HEADER + "    return model(x=x).y\n")
