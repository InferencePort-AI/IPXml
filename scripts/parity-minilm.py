"""Compare a real pinned embedding model to the same ONNX graph in Python.
Python is a test oracle only, not required by the deployed IPXml runtime."""
from pathlib import Path
import json
import subprocess
import sys
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

root=Path(sys.argv[1])
recipe=Path(sys.argv[2] if len(sys.argv)>2 else "examples/recipes/minilm.yaml").resolve()
cli=Path("target/release/ipxml-recipe").resolve()
tokenizer=Tokenizer.from_file(str(root/"tokenizer.json"))
tokenizer.enable_truncation(max_length=256)
tokenizer.no_padding()
session=ort.InferenceSession(str(root/"onnx/model.onnx"),providers=["CPUExecutionProvider"])
for text in ["A sentence about scientific research.", "The café serves breakfast.", "The same model should produce matching embeddings."]:
    encoded=tokenizer.encode(text)
    inputs={"input_ids":np.array([encoded.ids],dtype=np.int64),"attention_mask":np.array([encoded.attention_mask],dtype=np.int64),"token_type_ids":np.array([encoded.type_ids],dtype=np.int64)}
    hidden=session.run(["last_hidden_state"],inputs)[0]
    mask=inputs["attention_mask"][...,None]
    pooled=(hidden*mask).sum(axis=1)/mask.sum(axis=1)
    expected=pooled/np.linalg.norm(pooled,axis=-1,keepdims=True)
    path=root.parent/"minilm-input.json"
    path.write_text(json.dumps({"text":text}))
    actual=json.loads(subprocess.check_output([str(cli),"predict","--recipe",str(recipe),"--artifact-root",str(root),"--input",str(path)]))["outputs"]["embedding"]
    assert actual["shape"]==[1,384],actual["shape"]
    np.testing.assert_allclose(np.array(actual["data"]).reshape(1,384),expected,rtol=2e-3,atol=2e-4)
print("MiniLM ONNX + tokenizer + pooling + normalization reference parity passed")
