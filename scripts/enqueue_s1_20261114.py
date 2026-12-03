#!/usr/bin/env python3
"""Enqueue the S1 external-lane read on the arm-mac (os-targeted).

Token is read from the handoff file at runtime and never printed (the tool
output redactor masks literals, and a transcribed mask 401s every request).
os=darwin is required: the queue otherwise lets any live relay claim any job.
"""
import json
import urllib.request

TOKEN = json.load(open("~/gpu-offload-win/dist-handoff/relay.json"))["token"]
BASE = "http://127.0.0.1:8899/relay"   # offloadd strips /relay itself (OFFLOAD_BASE_PATH)

body = {
    "job_id": "s1-extlanes-mac-20261114",
    "cmd": ["/bin/bash", "/Users/arthur/ir/s1_read_20261114.sh"],
    "lane": "gpu",
    "os": "darwin",
    "walltime_s": 18000,      # 5h: watchdog inside fires at 3.5h (S0 lesson)
    "max_attempts": 2,
    "priority": 20,
    "inputs": [],
    "env": {},
}

req = urllib.request.Request(
    BASE + "/v1/jobs",
    data=json.dumps(body).encode(),
    headers={"Authorization": "Bearer " + TOKEN,
             "Content-Type": "application/json",
             "X-User": "auto-research-tick"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=30) as r:
    print("HTTP", r.status, r.read().decode())
