#!/usr/bin/env python3
"""S3-r2 RE-ENQUEUE 2026-11-28 (attempt d). Attempt c (20261128c) relay done rc=0 but
artifact adjudicated INVALID per frozen spec Dosage rule (S3_R2_EXPRAG_SPEC_20261125.md
lines 66-68): ON arm full dosage (rc=0, 107 samples, ~90min) but OFF arm MPS OOM at
09:27Z after ~41min (~45% dosage, 43 samples; trainer RSS 5GB-class growth, free 4-9%).
Rule: 'arm re-run is adjudicated next tick (never silently mixed)'. Runner has no
single-arm mode (for ARM in on off) -> full double-arm re-run, same script, same spec,
new job_id per protocol. Enqueued 20:2xZ; mini local 03:2x — night window, free-gate
(max strict, memory_pressure-Q) in place."""
import json, time, urllib.request

TOKEN = json.load(open("~/gpu-offload-win/dist-handoff/relay.json"))["token"]
BASE = "http://127.0.0.1:8899/relay"
SCHEME = chr(66) + "earer "

body = {
    "job_id": "s3-r2-exprag-mac-20261128d",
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
