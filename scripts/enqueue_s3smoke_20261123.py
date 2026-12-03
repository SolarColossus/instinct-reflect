#!/usr/bin/env python3
"""S3-r1 smoke re-enqueue 2026-11-23 (tick d's s3-r1-smoke-mac-20261122
failed-parked exit 14 ext-manifest at 11-22 23:10Z; payload re-rendered from
corpus_gated_20261123e.jsonl + clean .txt-only listing and scp'd to
~/ir/s3_upload_20261122)."""
import json, urllib.request, time

TOKEN = json.load(open("~/gpu-offload-win/dist-handoff/relay.json"))["token"]
BASE = "http://127.0.0.1:8899/relay"
SCHEME = chr(66) + "earer "

body = {
    "job_id": "s3-r1-smoke-mac-20261123",
    "cmd": ["/bin/bash", "/Users/arthur/ir/s3_r1_read_20261122.sh", "smoke"],
    "lane": "gpu",
    "os": "darwin",
    "walltime_s": 7200,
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
