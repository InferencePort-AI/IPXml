import json,pathlib,subprocess,sys
root=pathlib.Path(sys.argv[1]);cli="target/debug/ipxml-recipe"
recipe=root/"scaffold.yaml";raw=root/"scaffold-input.json"
args=[cli,"scaffold","--artifact-root",str(root),"--model","batch.onnx","--output",str(recipe)]
subprocess.check_call(args)
assert subprocess.run(args,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=0
raw.write_text(json.dumps({"input_0":{"shape":[1,2],"data":[2.0,3.0]}}))
out=json.loads(subprocess.check_output([cli,"predict","--recipe",str(recipe),"--artifact-root",str(root),"--input",str(raw)]))
assert out["outputs"]["y"]["data"]==[2.0,3.0],out

# A known graph dtype mismatch must be rejected by check before inference.
bad=root/"invalid-type.yaml"
bad.write_text(recipe.read_text().replace("type: float32","type: int64",1))
assert subprocess.run([cli,"check","--recipe",str(bad),"--artifact-root",str(root)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=0

lock=root/"artifact-lock.json"
base_args=["--recipe",str(recipe),"--artifact-root",str(root)]
subprocess.check_call([cli,"lock",*base_args,"--output",str(lock)])
subprocess.check_call([cli,"verify",*base_args,"--lock",str(lock)])
original=recipe.read_bytes()
try:
    recipe.write_bytes(original+b"\n# changed\n")
    assert subprocess.run([cli,"verify",*base_args,"--lock",str(lock)],capture_output=True).returncode!=0
finally:
    recipe.write_bytes(original)
