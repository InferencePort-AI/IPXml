"""Exercise typed HTTP prediction, SSE output, and state isolation."""
import json, os, sys, time, urllib.request, urllib.error
base=sys.argv[1]
key=os.environ["IPXML_API_KEY"]
def request(path, body=None, authenticated=True):
    headers={"Authorization":"Bearer "+key} if authenticated else {}
    if body is not None: headers["Content-Type"]="application/json"
    return urllib.request.urlopen(urllib.request.Request(base+path, data=None if body is None else json.dumps(body).encode(),headers=headers),timeout=10)
for _ in range(60):
    try:
        with request("/health/ready",authenticated=False) as r:
            if r.status==200: break
    except OSError: pass
    time.sleep(.5)
else: raise RuntimeError("Server not ready")
body={"initial":[9007199254740993]}
with request("/v1/metadata") as r: assert json.load(r)["recipe_version"]==1
with request("/v1/predict",body) as r: assert json.load(r)["outputs"]["result"]["data"]==[9007199254740995]
with request("/v1/stream",body) as r:
    events=[]; event=None
    for line in r:
        line=line.decode().strip()
        if line.startswith("event:"): event=line[6:].strip()
        elif line.startswith("data:"): events.append((event,json.loads(line[5:].strip())))
    assert [e for e,_ in events]==["output","output","done"],events
    assert [v["value"]["data"][0] for e,v in events if e=="output"]==[9007199254740994,9007199254740995]
    assert events[-1][1]["outputs"]["result"]["data"]==[9007199254740995]
with request("/v1/predict",body) as r: assert json.load(r)["outputs"]["result"]["data"]==[9007199254740995]
try:
    request("/v1/stream",body,False)
    raise AssertionError("stream accepted missing key")
except urllib.error.HTTPError as e: assert e.code==401
print("Typed HTTP, incremental SSE events, and state isolation passed")
