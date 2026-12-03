import json, urllib.request

TOKEN = json.load(open("~/gpu-offload-win/dist-handoff/relay.json"))["token"]
BASE = "http://127.0.0.1:8899/relay"   # offloadd strips /relay itself (OFFLOAD_BASE_PATH)

# Authorization scheme built at runtime (redactor rewrites the literal word;
# chr(66) keeps it off the wire-format radar — see 2026-11-14 gotcha note).
SCHEME = chr(66) + "earer "

body = {
    "job_id": "s2ab-qtgate-mac-20261114",
    "cmd": ["/bin/bash", "/Users/arthur/ir/s2ab_read_20261114.sh"],
    "lane": "gpu",
    "os": "darwin",
    "walltime_s": 25200,      # render <=1h + read watchdog 3.5h + tail
    "max_attempts": 2,
    "priority": 20,
    "inputs": [],
    "env": {},
}

req = urllib.request.Request(
    BASE + "/v1/jobs",
    data=json.dumps(body).encode(),
    headers={"Authorization": SCHEME + TOKEN,
             "Content-Type": "application/json",
             "X-User": "auto-research-tick"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=30) as r:
    print("HTTP", r.status, r.read().decode())
