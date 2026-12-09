import json
import os
import sys
import time
import urllib.request

base = sys.argv[1]
for _ in range(60):
    try:
        with urllib.request.urlopen(base + "/health/ready", timeout=2) as response:
            if response.status == 200:
                break
    except OSError:
        pass
    time.sleep(0.5)
else:
    raise RuntimeError("partitioned deployment did not become ready")

request = urllib.request.Request(base + "/v1/predict",
    data=json.dumps({"workload": [10, 2, 3]}).encode(),
    headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["IPXML_API_KEY"]})
with urllib.request.urlopen(request, timeout=10) as response:
    result = json.load(response)
assert result["outputs"]["estimate"] == 17.0, result
assert result["outputs"]["normalized"]["shape"] == [1, 1], result
assert result["outputs"]["normalized"]["data"] == [1.0], result
assert [stage["model"] for stage in result["timing"]["stages"]] == ["encoder", "head"], result
print("External weights and partitioned declarative inference passed")
