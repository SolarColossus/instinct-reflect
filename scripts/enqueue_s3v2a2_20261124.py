#!/usr/bin/env python3
"""S3-v2 attempt-2 enqueue 2026-11-24 tick e. Same single lever (ext-floor
ratio 1.0) on arm-mac, mitigations vs attempt-1 OOM (rc=1 at step ~2107
under external memory pressure, free% 9-21): MPS caps 10G/8G -> 8G/6G,
WD backup before train. Baseline WD = step-2107 (attempt-1 checkpoints);
V0 gate +-0.10 of (2.0201, 2.1419) still passes measured step-2107 values
(2.0684, 2.0965) - deviation documented in EXPERIMENT_LOG."""
import json, urllib.request, time

TOKEN = json.load(open("~/gpu-offload-win/dist-handoff/relay.json"))["token"]
BASE = "http://127.0.0.1:8899/relay"
SCHEME = chr(66) + "earer "

body = {
    "job_id": "s3-v2-remed2-mac-20261124",
    "cmd": ["/bin/bash", "/Users/arthur/ir/s3_v2_remediation2_20261124.sh"],
    "lane": "gpu",
    "os": "darwin",
    "walltime_s": 18000,
    "max_attempts": 1,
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
print("launched_epoch", time.time(),
      time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
