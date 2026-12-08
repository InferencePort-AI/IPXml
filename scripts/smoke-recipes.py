import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1])
bin = Path("target/debug/ipxml-recipe").resolve()
examples = Path("examples/recipes").resolve()

def predict(recipe, body):
    p = root / "input.json"
    p.write_text(json.dumps(body))
    result = subprocess.check_output([str(bin), "predict", "--recipe", str(examples / recipe), "--artifact-root", str(root), "--input", str(p)])
    return json.loads(result)["outputs"]

assert predict("loop.yaml", {"initial": [9007199254740993]}) == {
    "result": {"dtype":"int64","shape":[1,1],"data":[9007199254740995]},
    "reached":{"dtype":"bool","shape":[],"data":[True]},
}
assert predict("tokenize.yaml", {"text":"Hello worlds"}) == {
    "ids":{"dtype":"int64","shape":[1,6],"data":[2,4,5,6,3,0]},
    "attention_mask":{"dtype":"int64","shape":[1,6],"data":[1,1,1,1,1,0]},
    "text":"hello worlds",
}
assert predict("half.yaml", {"data":[1.5,2.5]})["result"] == {"dtype":"float16","shape":[1,2],"data":[1.5,2.5]}
print("Typed recipe, loop, tokenizer and half-precision smoke checks passed")
