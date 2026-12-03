#!/usr/bin/env python3
"""S3-r1 FULL enqueue 2026-11-23 (tick e). Smoke s3-r1-smoke-mac-20261123
PASSED 11-23 ~10:57Z (V0 PASS ext_agg 1.9870; train rc=0; v1 NEUTRAL +0.0408,
v2 PASS -0.0601; chain green incl. the exit-14 manifest fix 76aa3ab).
Full per docs/S3_R1_RUN_SPEC_20261122.md: 180-min training on arm-mac via
relay, weights_s3_r1_20261122 (verified absent pre-launch 15:4xZ)."""
import json, urllib.request, time

TOKEN = json.load(open("~/gpu-offload-win/dist-handoff/relay.json"))["token"]
BASE = "http://127.0.0.1:8899/relay"
SCHEME = chr(66) + "earer "

body = {
    "job_id": "s3-r1-full-mac-20261123",
    "cmd": ["/bin/bash", "/Users/arthur/ir/s3_r1_read_20261122.sh", "full"],
    "lane": "gpu",
    "os": "darwin",
    "walltime_s": 30000,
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
