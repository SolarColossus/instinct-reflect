#!/usr/bin/env bash
# loop_ctl.sh — continuous auto-research loop mode.
#   loop_ctl.sh status|on [PROMPT]|off
# On = enabled flag + wake schedule in data/loop/loop.json. The weekly
# corpus-watch cron and any manual fires check the flag; loop ticks run the
# PROMPT via `hermes chat -q` detached, wrapped so each tick can hibernate
# gufo (GPU released for training/experiments) and wake it afterwards.
set -u
DIR=.
LOOP=$DIR/data/loop/loop.json
HIB=$DIR/scripts/gufo_hibernate.sh

st() { python3 -c "import json;d=json.load(open('$LOOP'));print(d.get('enabled'))" 2>/dev/null; }

case "${1:-status}" in
  status) cat "$LOOP" 2>/dev/null || echo '{"enabled":false}'
          echo "mode=$(cat ~/shared-state.d/loop_mode 2>/dev/null || echo alternate) gap_min=${LOOP_MIN_GAP_MIN:-120} slot_max=${GUFO_SLOT_MAX_ACTIVE:-2}" ;;
  on)
    shift
    PROMPT="${*:-Run one auto-research loop iteration per ./README.md and docs runbooks: check corpus gates; for any gated training/experiment step that needs the iGPU, wrap it in ./scripts/gufo_hibernate.sh run so gufo yields the GPU, and log outcomes as trajectories.}"
    python3 - "$PROMPT" <<'EOF'
import json, sys, os
from datetime import datetime, timezone
p = os.environ.get("LOOPJSON", "./data/loop/loop.json")
old = {}
try: old = json.load(open(p))
except Exception: pass
old.update({"enabled": True, "prompt": sys.argv[1],
            "since": datetime.now(timezone.utc).isoformat(timespec="seconds")})
json.dump(old, open(p + ".tmp", "w"), indent=1)
os.replace(p + ".tmp", p)
EOF
    echo "loop: engaged. $(cat "$LOOP" | head -c 200)" ;;
  off)
    python3 - <<'EOF'
import json, os
from datetime import datetime, timezone
p = "./data/loop/loop.json"
d = {}
try: d = json.load(open(p))
except Exception: pass
d["enabled"] = False
d["off_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
json.dump(d, open(p + ".tmp", "w"), indent=1)
os.replace(p + ".tmp", p)
EOF
    echo "loop: disengaged" ;;
  tick)
    # One loop iteration. The tick's own reasoning runs on gufo, so gufo must
    # be UP for the tick; the prompt's heavy steps are expected to use
    # `gufo_hibernate.sh run <train-cmd>` (hibernate around GPU work only).
    # Every engaged tick delivers a progress log (user request 2026-10-24):
    # full tick output archived under runs/loop_ticks/, compact summary to
    # stdout (= cron delivery).
    EN=$(st); [ "$EN" = "True" ] || exit 0   # disabled -> silent (watchdog pattern)
    # Fast-poll + min-interval (2026-10-25): cron fires this tick every 30 min,
    # but a REAL tick happens at most once per AR_TICK_MIN_INTERVAL (default
    # 240 = the old 4h cadence). While the user-activity gate is busy the 30-min
    # fires stay silent and just re-probe, so we don't waste a 4h slot.
    NOW_E=$(date +%s)
    MIN_INT=${AR_TICK_MIN_INTERVAL:-180}
    FIRE_NOW=$DIR/data/loop/fire_now
    if [ -f "$FIRE_NOW" ]; then
      # one-shot manual fire (user request): bypass min-interval; user
      # explicitly asked for this tick, so also honor it past the activity gate
      # once (removed immediately = consumed). Manual fire also bypasses the
      # IR/SP alternation token (user explicitly asked for THIS tick now).
      MIN_INT=0
      FORCE_ALT=1
      rm -f "$FIRE_NOW"
    else
      FORCE_ALT=0
    fi
    # Scheduling mode (user directive 2026-12-01): shared-state.d/loop_mode
    # = alternate|ir|sp. 'sp' -> the loop is dedicated to Stellar Prophecy and
    # IR holds silently; 'ir' -> IR runs regardless of the turn token (SP
    # mirrors this in sp_loop_ctl.sh). Manual fire_now bypasses mode too.
    MODE=$(cat ~/shared-state.d/loop_mode 2>/dev/null || echo alternate)
    case "$MODE" in alternate|ir|sp) ;; *) MODE=alternate ;; esac
    if [ "$FORCE_ALT" != 1 ] && [ "$MODE" = sp ]; then
      exit 0   # dedicated to SP -> IR silent
    fi
    # IR/SP alternation (user directive 2026-11-10, alternate mode only): the
    # two loops take turns — a real tick only fires when the shared turn token
    # says "ir". The token flips on every REAL tick (not on gate/throttle
    # skips), so a held tick does not steal the other loop's turn.
    TURN=~/shared-state.d/loop_turn
    mkdir -p ~/shared-state.d
    [ -f "$TURN" ] || echo ir > "$TURN"
    if [ "$FORCE_ALT" != 1 ] && [ "$MODE" = alternate ] && [ "$(cat "$TURN" 2>/dev/null)" != "ir" ]; then
      exit 0   # not our turn -> silent; SP fires next in the 30-min grid
    fi
    # NB: turn is NOT consumed here — only a real committed tick flips it.
    # If the activity gate holds this tick below, IR stays the turn owner.
    # Shared inter-loop gap (user rhythm 2026-12-01: >= 2h between ANY two
    # real ticks, alternating OR dedicated): a real tick also requires the
    # LAST real tick from EITHER loop to be >= LOOP_MIN_GAP_MIN (default 120)
    # minutes ago. Without this, both 30-min crons would tick at 30-min spacing.
    GAP=${LOOP_MIN_GAP_MIN:-120}
    SHARED_LAST=~/shared-state.d/loop_last_tick_epoch
    SL=$(cat "$SHARED_LAST" 2>/dev/null || echo 0)
    case "$SL" in (''|*[!0-9]*) SL=0;; esac
    if [ "$FORCE_ALT" != 1 ] && [ $(( NOW_E - SL )) -lt $(( GAP * 60 )) ]; then
      exit 0
    fi
    LAST_E=$(cat "$DIR/data/loop/last_tick_epoch" 2>/dev/null || echo 0)
    # Robust: a 2026-10-31 incident clobbered this file with a `date -u`
    # string ("Sat Oct 31 ...") and the set -u arithmetic below killed every
    # tick for 12h. Non-numeric -> treat as epoch 0 (fire).
    case "$LAST_E" in (''|*[!0-9]*) LAST_E=0;; esac
    # Min-interval throttle is REPLACED by the alternation token (turn-based
    # cadence, user directive 2026-11-10): with turns flipping every 30-min
    # cron fire, each loop naturally ticks every ~1.5h given tick duration.
    # Keep MIN_INT only as an emergency override for forced manual fires.
    if [ "$FORCE_ALT" = 1 ] && [ $(( NOW_E - LAST_E )) -lt $(( MIN_INT * 60 )) ] && [ "$MIN_INT" != "0" ]; then
      exit 0
    fi
    # User-activity gate REMOVED (user directive 2026-12-01): ticks must never
    # be held or interrupted by chat activity - the gufo slot gate below is the
    # SOLE overload protection (bot-chat + tick = 2 live sessions max; when the
    # user's chats already fill the cap the tick simply waits for a slot).
    # gufo slot cap (user directive 2026-12-01): at most 2 live sessions on
    # gufo TOTAL - bot-chat + this tick. Holds (announce once/hour) when any
    # other combination already fills the cap. Manual fire_now bypasses.
    if [ "$FORCE_ALT" != 1 ]; then
      SLOT_MSG=$(python3 ~/scripts/gufo_slot_gate.py 2>&1)
      if [ $? -ne 0 ]; then
        SLOT_SPELL=$DIR/data/loop/slot_spell
        SLOT_NOW=$(date -d @$(( NOW_E / 3600 )) +%Y%m%d%H 2>/dev/null || date +%Y%m%d%H)
        if [ ! -f "$SLOT_SPELL" ] || [ "$(cat "$SLOT_SPELL" 2>/dev/null)" != "$SLOT_NOW" ]; then
          echo "$SLOT_NOW" > "$SLOT_SPELL"
          echo "auto-research tick held: $SLOT_MSG — retrying every 30 min"
        fi
        exit 0
      fi
      rm -f "$DIR/data/loop/slot_spell" 2>/dev/null
    fi
    echo "$NOW_E" > "$DIR/data/loop/last_tick_epoch"
    # Real IR tick is committing: stamp the shared last-tick time and flip
    # the turn token to SP.
    echo "$NOW_E" > ~/shared-state.d/loop_last_tick_epoch
    echo sp > ~/shared-state.d/loop_turn
    TICKLOG=$DIR/runs/loop_ticks/$(date +%Y%m%d_%H%M%S).log
    mkdir -p "$DIR/runs/loop_ticks"
    PROMPT=$(python3 -c "import json;print(json.load(open('$LOOP'))['prompt'])")
    # 2026-11-12 FIX: three ticks (2026-11-11 21:34, 2026-11-12 01:20 + one
    # settle-hold) died on "gufo not ready after 900s": after a long hibernate
    # the page cache is cold and gufo's 111 GiB load takes far longer than the
    # ~90s warm loads seen in runs/hibernate/run.log. Ensure-wait raised to
    # 2400s; the settle-check below still guards against mid-respawn fires.
    "$HIB" up 2400 "loop-tick-ensure" >"$TICKLOG" 2>&1
    if [ $? -ne 0 ]; then
      echo "auto-research tick FAILED: gufo did not come up"
      cat "$TICKLOG" | tail -5
      exit 1
    fi
    # 2026-10-26 FIX: `hermes` is not on the PATH of non-login shells (pod);
    # tick failed rc=127. Call the binary directly.
    # 2026-10-31 FIX: settle-check before spawning the session. A tick fired
    # while s6 was mid-respawn of gufo: `up` saw 200 from the old orphan,
    # s6 then swapped in a fresh process -> full model load -> first chat
    # call got 503 Loading model and the session died with 0 tool calls.
    # Require 3 consecutive stable 200s (20s apart) so a respawn/reload window
    # is caught here instead of by the session.
    SETTLE_OK=0
    for _i in $(seq 1 30); do
      n=0
      for _j in 1 2 3; do
        [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:8731/v1/models 2>/dev/null)" = "200" ] && n=$((n+1))
        sleep 20
      done
      [ "$n" -eq 3 ] && { SETTLE_OK=1; break; }
    done
    if [ "$SETTLE_OK" -ne 1 ]; then
      echo "auto-research tick held: gufo API not stable (respawn/reload in progress) — retrying next fire"
      exit 0
    fi
    # TICK-IN-FLIGHT sentinel (2026-11-23): gufo serves 2 slots at ~6 tok/s, and
    # an IR tick sharing them with the hourly backfill lane overran its 3000s cap
    # (measured 2026-11-22: 4/6 IR ticks died at exactly the cap). The lane yields
    # while this file names a live pid; the lane's age cap covers a SIGKILL.
    INFLIGHT=~/shared-state.d/tick_in_flight_ir
    echo "$$ $(date -u +%s) ir" > "$INFLIGHT"
    trap 'rm -f ~/shared-state.d/tick_in_flight_ir' EXIT
    # Graceful cap: cron hard-kills the wrapper at 3600s; TERM at 2700
    # (45 min, user directive 2026-11-23) leaves 15 min of slack so the tick's
    # closing sequence lands INSIDE the budget and rc stays 0. Two 45-min loops
    # + the 90-min shared gap = strict IR/SP alternation with clear air.
    # (Pre-2700 cap plus up to 2 API-death resumes of <=280s each.)
    timeout --kill-after=120 2700 /opt/hermes/bin/hermes chat -q "$PROMPT" >>"$TICKLOG" 2>&1
    RC=$?
    # API-death recovery (2026-10-26): the tick reasons ON gufo (8731), so any
    # `gufo_hibernate.sh run` mid-tick kills its own API -> "API call failed
    # after 3 retries: Connection error" (seen 2026-10-28 ticks: training
    # finished but session died before logging). Recovery loop: if the tick
    # died with that signature, wake gufo, then RESUME the dead session so it
    # backfills trajectories/state instead of losing the tick. Up to 2 resumes.
    HIB_API=http://127.0.0.1:8731/v1/models
    api_ok() { [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' "$HIB_API" 2>/dev/null)" = "200" ]; }
    RESUMES=0
    while [ $RC -ne 0 ] && grep -q "API call failed after 3 retries" "$TICKLOG" 2>/dev/null && [ $RESUMES -lt 2 ]; do
      RESUMES=$((RESUMES+1))
      SID=$(grep -oE "hermes --resume [0-9]{8}_[0-9]{6}_[a-z0-9]+" "$TICKLOG" | tail -1 | awk '{print $3}')
      echo "tick: API-death detected; waking gufo for resume $RESUMES" >> "$TICKLOG"
      "$HIB" up 1200 "tick-resume-wake" >>"$TICKLOG" 2>&1
      api_ok || break
      if [ -n "${SID:-}" ]; then
        # Same budget discipline as the main chat call: <=280s per resume so
        # main(3000) + wake + 2 resumes stays under the 3600s cron hard-kill.
        timeout --kill-after=60 280 /opt/hermes/bin/hermes --resume "$SID" -q "Your previous session died with an API connection error (gufo was hibernated for a heavy GPU step). Do NOT redo finished work: inspect the results/logs of any launched GPU step, backfill any missing trajectories (score + outcome), leave state resumable, and finish the tick report." >>"$TICKLOG" 2>&1
      else
        break
      fi
      RC=$?
    done
    # progress summary for delivery
    CNT=$(cat "$DIR"/data/trajectories/trajectories-*.jsonl 2>/dev/null | python3 -c "import sys,json
n=s=0
for l in sys.stdin:
    if l.strip():
        n+=1
        try:
            if json.loads(l).get('score') is not None: s+=1
        except Exception: pass
print(f'{n} total / {s} scored')")
    echo "═══ auto-research tick $(date '+%Y-%m-%d %H:%M %Z') rc=$RC ═══"
    echo "corpus: $CNT"
    echo "─── tick report (last 40 lines; full log: $TICKLOG) ───"
    tail -40 "$TICKLOG"
    # Tracked progress: mirror the tick onto the pt-ai board seed card
    # t_975c3f59 (user request 2026-10-28). Fail-soft + idempotent per tick.
    bash "$DIR/scripts/kanban_post_tick.sh" "$TICKLOG" \
      "auto-research tick $(date '+%Y-%m-%d %H:%M %Z') rc=$RC | corpus: $CNT | full log: $TICKLOG
$(tail -15 "$TICKLOG")" >/dev/null 2>&1 || true
    ;;
  *) echo "usage: loop_ctl.sh {status|on [PROMPT]|off|tick}"; exit 2 ;;
esac
