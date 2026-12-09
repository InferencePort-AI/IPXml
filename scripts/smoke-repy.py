"""Compile a real plugin entry point, then run the emitted recipe in Rust."""
import json
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1])
recipe = root / "repy-identity.recipe.yaml"
subprocess.check_call(["repy", "examples/recipes/identity.repy", "--plugin", "ipxml",
                       "--target", "ipxml", "-o", str(recipe)])
raw = root / "repy-input.json"
raw.write_text(json.dumps({"x": [2.0, -3.0]}))
cmd = ["target/debug/ipxml-recipe", "--help"]
subprocess.check_call(cmd)
out = json.loads(subprocess.check_output(["target/debug/ipxml-recipe", "predict",
    "--recipe", str(recipe), "--artifact-root", str(root), "--input", str(raw)]))
assert out["outputs"]["result"]["data"] == [4.0, 0.0], out
# Compile the real embedding example as well; graph parity is a separate workflow.
subprocess.check_call(["repy", "examples/recipes/minilm.repy", "--plugin", "ipxml",
                       "--target", "ipxml", "--check"])
print("REPY entry point -> recipe -> Rust inference passed")

parallel = root / "repy-parallel.recipe.yaml"
subprocess.check_call(["repy", "examples/recipes/parallel.repy", "--plugin", "ipxml",
                       "--target", "ipxml", "-o", str(parallel)])
out = json.loads(subprocess.check_output(["target/debug/ipxml-recipe", "predict",
    "--recipe", str(parallel), "--artifact-root", str(root), "--input", str(raw)]))
assert out["outputs"]["result"]["data"] == [8.0, 0.0], out
