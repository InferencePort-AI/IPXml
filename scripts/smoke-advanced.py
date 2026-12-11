import concurrent.futures, json, os, pathlib, subprocess, sys, threading, time, urllib.error, urllib.request
root=pathlib.Path(sys.argv[1])
cli=pathlib.Path("target/debug/ipxml-recipe").resolve()
examples=pathlib.Path("examples/recipes").resolve()
def predict(recipe,body):
    p=root/"advanced-input.json";p.write_text(json.dumps(body))
    return json.loads(subprocess.check_output([str(cli),"predict","--recipe",str(examples/recipe),"--artifact-root",str(root),"--input",str(p)]))
assert predict("generate-cached.yaml",{"initial":[1]})["outputs"]["tokens"]["data"]==[1,1,1,2]
bound=predict("bound.yaml",{"x":[2,-3]})
assert bound["outputs"]["result"]["data"]==[2.0,-3.0],bound
assert all(s["io_binding"] for s in bound["timing"]["stages"]),bound
p=predict("parallel.yaml",{"x":[2,-3]})
assert p["outputs"]["result"]["data"]==[9.0,0.0],p
assert all(s["parallel"] for s in p["timing"]["stages"]),p
base="http://127.0.0.1:8083"
server=subprocess.Popen(["target/debug/ipxml-serve","--recipe",str(examples/"batch.yaml"),"--artifact-root",str(root),"--bind","127.0.0.1:8083","--batch-size","4","--batch-wait-ms","50"])
try:
    for _ in range(60):
        try:
            with urllib.request.urlopen(base+"/health/ready",timeout=1) as r:
                if r.status==200:break
        except OSError:pass
        time.sleep(.2)
    else:raise RuntimeError("Batch server not ready")
    barrier=threading.Barrier(4)
    def call(i):
        barrier.wait()
        req=urllib.request.Request(base+"/v1/predict",data=json.dumps({"x":[i,i+1]}).encode(),headers={"Authorization":"Bearer "+os.environ["IPXML_API_KEY"],"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=10) as r:return json.load(r)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(call,range(4)))
    assert all(r["outputs"]["result"]["data"]==[i,i+1] for i,r in enumerate(rows)),rows
    assert max(r["batch_size"] for r in rows)>1,rows
    # A request rejected by the batch shape check explains itself.
    req=urllib.request.Request(base+"/v1/predict",data=json.dumps({"x":[1]}).encode(),headers={"Authorization":"Bearer "+os.environ["IPXML_API_KEY"],"Content-Type":"application/json"})
    try:
        urllib.request.urlopen(req,timeout=10);raise AssertionError("malformed batch request accepted")
    except urllib.error.HTTPError as err:
        body=json.load(err)
        assert err.code==400 and body["error"]["code"]=="invalid_input" and body["error"]["message"],body
finally:
    server.terminate();server.wait(timeout=10)
print("Cached decoding, native parallel graphs, scalar fusion and real dynamic batching passed")

base="http://127.0.0.1:8084"
server=subprocess.Popen(["target/debug/ipxml-serve","--recipe",str(examples/"continuous.yaml"),"--artifact-root",str(root),"--bind","127.0.0.1:8084","--continuous-batch-size","4","--batch-wait-ms","50"])
try:
    for _ in range(60):
        try:
            with urllib.request.urlopen(base+"/health/ready",timeout=1) as r:
                if r.status==200:break
        except OSError:pass
        time.sleep(.2)
    else:raise RuntimeError("Continuous server not ready")
    barrier=threading.Barrier(4)
    def decode(i):
        barrier.wait()
        req=urllib.request.Request(base+"/v1/predict",data=json.dumps({"initial":[1],"cache":[i]}).encode(),headers={"Authorization":"Bearer "+os.environ["IPXML_API_KEY"],"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=10) as r:return json.load(r)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(decode,range(4)))
    assert [r["outputs"]["tokens"]["data"] for r in rows]==[[1,1,1,2],[1,1,2],[1,2],[2]],rows
    assert max(max(r["timing"]["decode_batch_sizes"]) for r in rows)>1,rows
    assert any(len(set(r["timing"]["decode_batch_sizes"]))>1 for r in rows),rows
finally:
    server.terminate();server.wait(timeout=10)
print("Continuous recurrent decoding, independent cache rows and shrinking active batches passed")

prompt=predict("prompt.yaml",{"prompt":"hello"})
assert prompt["outputs"]["tokens"]["data"]==[2],prompt

dynamic=predict("dynamic.yaml",{"start":1})
assert dynamic["outputs"]["accumulated"]["data"]==[6],dynamic
assert dynamic["outputs"]["selected"]["data"]==[2],dynamic
assert dynamic["outputs"]["result"]["data"]==[3.0,3.0],dynamic

bad=root/"too-short-tokenizer.yaml"
bad.write_text((examples/"prompt.yaml").read_text().replace("max_length: 8","max_length: 1"))
raw=root/"bad-tokenizer-input.json";raw.write_text(json.dumps({"prompt":"hello"}))
p=subprocess.run([str(cli),"predict","--recipe",str(bad),"--artifact-root",str(root),"--input",str(raw)],capture_output=True,text=True)
assert p.returncode!=0 and "panicked" not in p.stderr,p.stderr
