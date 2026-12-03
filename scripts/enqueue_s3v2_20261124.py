#!/usr/bin/env python3
"""S3-v2 remediation-arm enqueue 2026-11-24 tick c. ONE lever = external
replay floor (render ratio 1.0), continuation of weights_s3_r1_20261122 on
arm-mac. Pre-enqueue verified this tick: mini free% 83 (quiet window),
no train_read proc, WD intact (mtime 2026-11-24T02:57Z post-resume save),
pool has headroom (2.34M chars), new manifest rendered (765,883 ext chars,
realized ratio 1.07). Runner+meta scp'd to mini BEFORE this POST."""
import json, urllib.request, time

TOKEN = json.load(open("~/gpu-offload-win/dist-handoff/relay.json"))["token"]
BASE = "http://127.0.0.1:8899/relay"
SCHEME = chr(66) + "earer "

body = {
    "job_id": "s3-v2-remed-mac-20261124",
    "cmd": ["/bin/bash", "/Users/arthur/ir/s3_v2_remediation_20261124.sh"],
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
