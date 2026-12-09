import json,pathlib,subprocess,sys
root=pathlib.Path(sys.argv[1]);cli="target/debug/ipxml-recipe"
recipe=root/"scaffold.yaml";raw=root/"scaffold-input.json"
args=[cli,"scaffold","--artifact-root",str(root),"--model","batch.onnx","--output",str(recipe)]
subprocess.check_call(args)
assert subprocess.run(args,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=0
raw.write_text(json.dumps({"input_0":{"shape":[1,2],"data":[2.0,3.0]}}))
out=json.loads(subprocess.check_output([cli,"predict","--recipe",str(recipe),"--artifact-root",str(root),"--input",str(raw)]))
assert out["outputs"]["y"]["data"]==[2.0,3.0],out
