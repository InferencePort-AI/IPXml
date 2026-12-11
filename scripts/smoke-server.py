"""Integration test for a running workload deployment; uses only the stdlib."""
import json
import os
import sys
import time
import urllib.error
import urllib.request

base = sys.argv[1].rstrip("/")
key = os.environ["IPXML_API_KEY"]

def raw_request(path, body=None, auth=True, headers=None):
    headers = dict(headers or {})
    if auth:
        headers["Authorization"] = "Bearer " + key
    if body is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=5) as res:
            return res.status, res.headers, res.read()
    except urllib.error.HTTPError as err:
        return err.code, err.headers, err.read()

def request(path, body=None, auth=True):
    status, _, payload = raw_request(path, body, auth)
    return status, json.loads(payload) if status == 200 else None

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

# Request-shape errors explain themselves; every response carries a request id.
status, headers, payload = raw_request("/v1/predict", {"workload": {"shape": [1, 3], "data": [1]}})
error = json.loads(payload)["error"]
assert status == 400 and error["code"] == "invalid_input" and "differ" in error["message"], (status, error)
assert len(headers["x-request-id"]) == 32, headers
status, headers, _ = raw_request("/v1/predict", {"workload": [10, 2, 3]}, headers={"X-Request-Id": "gateway-trace-1"})
assert status == 200 and headers["x-request-id"] == "gateway-trace-1", headers

# Prometheus metrics are authenticated and count the traffic above.
assert raw_request("/metrics", auth=False)[0] == 401
status, headers, payload = raw_request("/metrics")
text = payload.decode()
assert status == 200 and headers["content-type"].startswith("text/plain"), headers
samples = {}
for line in text.splitlines():
    if line and not line.startswith("#"):
        name, value = line.rsplit(" ", 1)
        samples[name] = float(value)
# Sent above: 7 successful predictions, 2 bad-shape 400s, one 422 and one 401.
assert samples['ipxml_requests_total{route="/v1/predict",status="200"}'] == 7, samples
assert samples['ipxml_requests_total{route="/v1/predict",status="400"}'] == 2, samples
assert samples['ipxml_requests_total{route="/v1/predict",status="422"}'] == 1, samples
assert samples['ipxml_requests_total{route="/v1/predict",status="401"}'] == 1, samples
assert samples['ipxml_request_duration_seconds_count{route="/v1/predict"}'] == 11, samples
assert samples['ipxml_request_duration_seconds_bucket{route="/v1/predict",le="+Inf"}'] == 11, samples
assert samples["ipxml_ready"] == 1 and samples["ipxml_workers_available"] == samples["ipxml_workers"] == 2, samples
assert request("/health/live", auth=False)[0] == 200
print("Persistent deployment smoke tests passed")
