#!/usr/bin/env python3
"""Teacher probe: run the local OpenAI-compatible server as the Phase-A
decision policy and log its choices as trajectories (bootstrap data for the
decision-model fine-tune).

  teacher_probe.py --url http://127.0.0.1:8731/v1 --model Hf tasks.jsonl

tasks.jsonl lines: {"task":..., "context":..., "options":{"a":"...","b":"..."}}
The teacher's pick is logged with ran=False; outcomes get back-patched by
`ar_log.py outcome` once the experiment actually runs.
"""
import argparse, json, os, re, sys, urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from ar import Trajectory, Candidate, TrajectoryLogger

SYSTEM = ("You are a research decision policy. Given a task, a state, and "
          "lettered options, reply with exactly one line: the letter of the "
          "best option.")


def ask(url, model, prompt, timeout=300):
    body = json.dumps({"model": model, "temperature": 0, "max_tokens": 2048,
                       "messages": [{"role": "system", "content": SYSTEM},
                                    {"role": "user", "content": prompt}]}
                      ).encode()
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions",
                                 data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    return d["choices"][0]["message"]["content"].strip()


def parse_choice(text, ids):
    m = re.search(r"\[?\s*([A-Za-z])\s*\]?", text)
    if m and m.group(1).lower() in ids:
        return m.group(1).lower()
    for i in ids:
        if re.search(rf"\b{i.upper()}\b", text):
            return i
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks")
    ap.add_argument("--url", default="http://127.0.0.1:8731/v1")
    ap.add_argument("--model", default="Hf")
    ap.add_argument("--root", default=None, help="trajectory dir (default data/trajectories)")
    a = ap.parse_args()
    log = TrajectoryLogger(a.root) if a.root else TrajectoryLogger()

    n_ok = n_fail = 0
    for line in open(a.tasks, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        ids = list(d["options"])
        prompt = (f"task: {d['task']}\nstate: {d.get('context','')}\noptions:\n"
                  + "\n".join(f"[{i.upper()}] {d['options'][i]}" for i in ids))
        try:
            text = ask(a.url, a.model, prompt)
        except Exception as e:  # noqa: BLE001
            print(f"ERR {d['task'][:40]!r}: {e}", file=sys.stderr)
            n_fail += 1
            continue
        choice = parse_choice(text, ids)
        if not choice:
            print(f"UNPARSED {d['task'][:40]!r}: {text!r}", file=sys.stderr)
            n_fail += 1
            continue
        t = Trajectory(task=d["task"], context=d.get("context", ""),
                       candidates=[Candidate(i, d["options"][i]) for i in ids],
                       choice=choice, reason=text.splitlines()[-1][:200])
        print(log.log(t), "<-", choice)
        n_ok += 1
    print(f"{n_ok} logged, {n_fail} failed", file=sys.stderr)
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
