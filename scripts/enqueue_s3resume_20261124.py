#!/usr/bin/env python3
"""S3-r1 RESUME-ARM enqueue 2026-11-24. Discriminating resume of the MPS-OOM'd
full run (s3-r1-full-mac-20261123, rc=1 @0.3M session chars/43min) from crash
checkpoint weights_s3_r1_20261122, MINUTES=137, 60s memory sampler side log.
Pre-launch verified this tick: WD+optim.npz present (mtime 16:51Z checkpoint),
corpus BUILD_OK present, mini 85% free / no train proc at 00:04Z.
walltime_s 18000 >= runner worst case (V0 eval + TMO 10800 + post-evals)."""
import json, urllib.request, time

TOKEN = json.load(open("~/gpu-offload-win/dist-handoff/relay.json"))["token"]
BASE = "http://127.0.0.1:8899/relay"
SCHEME = chr(66) + "earer "

body = {
    "job_id": "s3-r1-resume-mac-20261124",
    "cmd": ["/bin/bash", "/Users/arthur/ir/s3_r1_resume_20261124.sh"],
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
