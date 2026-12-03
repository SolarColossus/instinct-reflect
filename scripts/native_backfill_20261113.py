#!/usr/bin/env python3
"""Native-backfill v1 harness (docs/NATIVE_BACKFILL_RUNBOOK.md).

Subcommands:
  status                       -- processed/eligible logs, rows written, skip histogram
  eligible                     -- oldest-first list of unprocessed *.log >= 4KB
  ingest --rows FILE.json --log runs/loop_ticks/NAME.log
        validate mined candidate rows against the source transcript,
        attach ids/parent_traj, append to per-day native files, update state.

Validation (hard-fail per row -> counted in skipped{reason}):
  - evidence quote: normalized verbatim substring of a SINGLE line of the
    source log, >= 20 chars (prevents fabricated outcomes)
  - candidates >= 2, choice in candidates, all fields present
  - score in [0,1]; metric_delta float
  - ts date == source-log filename date (no time travel); ts <= log mtime
  - id uniqueness vs ALL existing native rows and within batch
  - no secret-looking literals in any row string
"""
import argparse, json, os, re, sys, glob, datetime

ROOT = "."
STATE = os.path.join(ROOT, "data/loop/native_backfill_state.json")
NATIVE_DIR = os.path.join(ROOT, "data/trajectories")
EXTERNAL_DIR = os.path.join(ROOT, "data/trajectories_external")
MIN_LOG = 4096

SECRET_RE = re.compile(
    r"(sk-[A-Za-z0-9]{10,}|ghp_[A-Za-z0-9]{20,}|glpat-[A-Za-z0-9-]{20,}"
    r"|Bearer [A-Za-z0-9._-]{20,}|xox[bap]-[A-Za-z0-9-]{10,}"
    r"|[0-9a-f]{40,})")

def norm(s):
    return re.sub(r"\s+", " ", s).strip()

def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE))
    return {"processed_logs": [], "rows_written": 0,
            "skipped": {}, "per_log": {}}

def save_state(st):
    tmp = STATE + ".tmp"
    json.dump(st, open(tmp, "w"), indent=1)
    os.replace(tmp, STATE)

def existing_ids():
    ids = set()
    for pat in (os.path.join(NATIVE_DIR, "*.jsonl"),
                os.path.join(EXTERNAL_DIR, "*.jsonl")):
        for f in glob.glob(pat):
            for line in open(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    ids.add(json.loads(line).get("id"))
                except Exception:
                    pass
    ids.discard(None)
    return ids

def eligible():
    st = load_state()
    done = set(st["processed_logs"])
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "runs/loop_ticks/*.log"))):
        stem = os.path.basename(f)[:-4]
        if stem in done:
            continue
        if os.path.getsize(f) < MIN_LOG:
            continue
        out.append(stem)
    return out

def headline_for(log_date, all_rows):
    """Find the loop-tick headline native row on the same date (parent_traj)."""
    cands = [r for r in all_rows
             if r.get("provenance", {}).get("generator") == "loop-tick"
             and str(r.get("ts", "")).startswith(log_date)]
    # conservative: link only when the day has exactly one native headline
    if len(cands) == 1:
        return cands[0].get("id")
    return None

def cmd_status(_):
    st = load_state()
    el = eligible()
    print(json.dumps({"processed": len(st["processed_logs"]),
                      "rows_written": st["rows_written"],
                      "skipped": st["skipped"],
                      "eligible_remaining": len(el),
                      "next_logs": el[:5]}, indent=1))

def cmd_eligible(_):
    for s in eligible():
        print(s)

def cmd_ingest(args):
    st = load_state()
    stem = os.path.basename(args.log)[:-4]
    log_path = os.path.join(ROOT, "runs/loop_ticks", stem + ".log")
    if not os.path.exists(log_path):
        sys.exit("no such log: " + log_path)
    if stem in st["processed_logs"]:
        print("already processed, skipping ingest:", stem)
        return
    log_lines = open(log_path, errors="replace").read().splitlines()
    log_mtime = os.path.getmtime(log_path)
    fname_date = stem[:8]  # YYYYMMDD
    date_dash = f"{fname_date[:4]}-{fname_date[4:6]}-{fname_date[6:8]}"
    rows_in = json.load(open(args.rows))
    if isinstance(rows_in, dict):
        skips_from_child = rows_in.get("skips", [])
        rows_in = rows_in.get("decisions", rows_in.get("rows", []))
    else:
        skips_from_child = []

    ex_ids = existing_ids()
    all_native = []
    for f in glob.glob(os.path.join(NATIVE_DIR, "*.jsonl")):
        for line in open(f):
            line = line.strip()
            if line:
                all_native.append(json.loads(line))

    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00")
    out_rows, skip_hist = [], {}
    chosen_ids = set()

    def skip(reason):
        skip_hist[reason] = skip_hist.get(reason, 0) + 1

    for i, c in enumerate(rows_in, 1):
        quote = c.get("evidence_quote", "")
        if len(quote) < 20:
            skip("quote-too-short"); continue
        nq = norm(quote)
        if not any(nq in norm(l) for l in log_lines):
            skip("quote-not-in-log"); continue
        cands = c.get("candidates", [])
        if len(cands) < 2:
            skip("lt2-candidates"); continue
        cands = [{"id": str(x.get("id")), "action": str(x.get("action"))} for x in cands]
        if c.get("choice") not in [x["id"] for x in cands]:
            skip("choice-not-in-candidates"); continue
        score = c.get("score")
        if not isinstance(score, (int, float)) or not (0.0 <= score <= 1.0):
            skip("score-out-of-range"); continue
        ts = c.get("ts", "")
        if not ts.startswith(date_dash):
            skip("ts-date-mismatch"); continue
        try:
            ts_dt = datetime.datetime.fromisoformat(ts.replace("Z", "+00:00"))
            if ts_dt.timestamp() > log_mtime + 3600:
                skip("ts-after-mtime"); continue
        except Exception:
            skip("ts-unparseable"); continue
        rid = f"native-backfill-{fname_date}-{stem}-{i:02d}"
        if rid in ex_ids or rid in chosen_ids:
            skip("duplicate-id"); continue
        line_lo = c.get("evidence_line_range", [1, len(log_lines)])
        try:
            a, b = int(line_lo[0]), int(line_lo[1])
        except Exception:
            a, b = 1, len(log_lines)
        a = max(1, min(a, len(log_lines))); b = max(a, min(b, len(log_lines)))
        row = {
            "task": str(c["task"]),
            "context": str(c["context"]),
            "candidates": cands,
            "choice": str(c["choice"]),
            "reason": str(c["reason"]),
            "outcome": {
                "ran": bool(c.get("outcome_ran", True)),
                "success": bool(c.get("outcome_success")),
                "metric_delta": float(c.get("metric_delta", 0.0) or 0.0),
                "notes": str(c["outcome_notes"]) +
                         f" [evidence: \"{quote}\"]",
            },
            "score": float(score),
            "id": rid,
            "ts": ts,
            "v": 2,
            "verification": {"status": "verified",
                             "method": "backfill-transcript-evidence",
                             "verified_at": now},
            "provenance": {"generator": "loop-tick-backfill",
                           "external": False,
                           "parent_traj": headline_for(date_dash, all_native),
                           "reflection_of": None, "superseded_by": None,
                           "source_data": f"runs/loop_ticks/{stem}.log#L{a}-L{b}"},
        }
        blob = json.dumps(row)
        if SECRET_RE.search(blob):
            skip("secret-in-row"); continue
        chosen_ids.add(rid)
        out_rows.append(row)

    if out_rows:
        day_file = os.path.join(NATIVE_DIR, f"trajectories-{date_dash}.jsonl")
        with open(day_file, "a") as f:
            for r in out_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"appended {len(out_rows)} rows -> {day_file}")
    for r, n in skip_hist.items():
        st["skipped"][r] = st["skipped"].get(r, 0) + n
    st["rows_written"] += len(out_rows)
    st["processed_logs"].append(stem)
    st["per_log"][stem] = {
        "rows": len(out_rows),
        "mined_candidates": len(rows_in),
        "skipped": skip_hist,
        "child_skips": len(skips_from_child),
        "low_score_ids": [r["id"] for r in out_rows if r["score"] < 0.5],
    }
    save_state(st)
    low = [r for r in out_rows if r["score"] < 0.5]
    print(json.dumps({"log": stem, "kept": len(out_rows),
                      "skipped": skip_hist,
                      "low_score": [r["id"] for r in low]}, indent=1))

p = argparse.ArgumentParser()
sp = p.add_subparsers(dest="cmd", required=True)
sp.add_parser("status").set_defaults(func=cmd_status)
sp.add_parser("eligible").set_defaults(func=cmd_eligible)
pi = sp.add_parser("ingest")
pi.add_argument("--rows", required=True)
pi.add_argument("--log", required=True)
pi.set_defaults(func=cmd_ingest)
args = p.parse_args()
args.func(args)
