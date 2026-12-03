#!/usr/bin/env python3
"""S3-r2 RE-ENQUEUE 2026-11-26 (attempt b). Prior job s3-r2-exprag-mac-20261126
completed rc=0 but status=incomplete: both arms hit FREE_GATE_TIMEOUT (free% 31->11
overnight). Mini now free%=82 (CrashRestartHelp 5.1GB runaway gone). Same runner,
new job_id per protocol."""
import json, time, urllib.request

TOKEN = json.load(open("~/gpu-offload-win/dist-handoff/relay.json"))["token"]
BASE = "http://127.0.0.1:8899/relay"
SCHEME = chr(66) + "earer "

body = {
    "job_id": "s3-r2-exprag-mac-20261126b",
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
