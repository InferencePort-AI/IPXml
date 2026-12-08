"""Integration test for a running workload deployment; uses only the stdlib."""
import json
import os
import sys
import time
import urllib.error
import urllib.request

base = sys.argv[1].rstrip("/")
key = os.environ["IPXML_API_KEY"]

def request(path, body=None, auth=True):
    headers = {"Authorization": "Bearer " + key} if auth else {}
    if body is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=5) as res:
            return res.status, json.load(res)
    except urllib.error.HTTPError as err:
        return err.code, None

for _ in range(60):
    try:
        if request("/health/ready", auth=False)[0] == 200:
            break
    except OSError:
        pass
    time.sleep(0.5)
else:
    raise RuntimeError("deployment did not become ready")

assert request("/v1/metadata", auth=False)[0] == 401
assert request("/v1/predict", {"workload": [10, 2, 3]}, auth=False)[0] == 401
status, meta = request("/v1/metadata")
assert status == 200 and meta["models"][0]["inputs"]
for _ in range(5):
    status, value = request("/v1/predict", {"workload": [10, 2, 3]})
    assert status == 200 and value["outputs"]["estimate"] == 17.0, (status, value)
    assert value["timing"]["stages"][0]["inference_ms"] >= 0
status, value = request("/v1/predict", {"workload": {"shape": [1, 3], "data": [20, 4, 6]}})
assert status == 200 and value["outputs"]["estimate"] == 29.0, (status, value)
assert request("/v1/predict", {"workload": {"shape": [1, 3], "data": [1]}})[0] == 400
assert request("/v1/predict", {"workload": {"shape": [1, 2], "data": [1, 2]}})[0] == 422
print("Persistent deployment smoke tests passed")
