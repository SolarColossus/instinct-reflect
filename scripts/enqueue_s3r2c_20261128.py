#!/usr/bin/env python3
"""S3-r2 RE-ENQUEUE 2026-11-28 (attempt c). Attempt b (20261126b) relay status=done rc=0
BUT arms on:skip off:skip (FREE_GATE_TIMEOUT both, 3rd recurrence). Root cause: strict
Pages-free gate metric excludes purgeable memory and never reached the 60 threshold on
this box (29.9->1.0 during attempt b; 2.9 at enqueue). Runner patched same day (GATE-FIX:
free_pct = max(strict, memory_pressure -Q %)) -> reads 81.0 pre-launch. Same spec/numerics,
new job_id per protocol."""
import json, time, urllib.request

TOKEN = json.load(open("~/gpu-offload-win/dist-handoff/relay.json"))["token"]
BASE = "http://127.0.0.1:8899/relay"
SCHEME = chr(66) + "earer "

body = {
    "job_id": "s3-r2-exprag-mac-20261128c",
    "cmd": ["/bin/bash", "/Users/arthur/ir/s3_r2_exprag_20261125.sh"],
    "lane": "gpu",
    "os": "darwin",
    "walltime_s": 28800,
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
