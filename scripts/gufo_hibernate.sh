#!/usr/bin/env bash
# gufo_hibernate.sh — free/reclaim the iGPU by stopping/starting the gufo s6
# longrun. Runs as the hermes user: /command/s6-svc is writable-pipe
# accessible (verified). gufo mlocks ~100 GiB and takes a while to load, so
# `up` waits for the API to answer before returning.
#
#   gufo_hibernate.sh status
#   gufo_hibernate.sh down                 stop gufo (frees GPU + mlocked RAM)
#   gufo_hibernate.sh up [max_wait_s]      start gufo, block until API ready
#   gufo_hibernate.sh timed MINUTES        down now, detached wake after MIN
#   gufo_hibernate.sh run CMD...           down, run CMD (logs to file), wake
#                                          detached: returns immediately
set -u
SVC=/run/service/gufo
S6=/command/s6-svc
API=http://127.0.0.1:8731/v1/models
STATE=./data/loop/hibernate.json
LOG_DIR=./runs/hibernate
mkdir -p "$(dirname "$STATE")" "$LOG_DIR"

# TRUE only on HTTP 200 — during model load lemond answers 503 "Loading
# model", and bare curl exits 0 on 503 (bug that killed the 2026-10-24 04:00
# tick: `up` said "gufo up after ~0s", first chat call died 503).
api_up() { [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' "$API" 2>/dev/null)" = "200" ]; }
s6stat() { $S6 -p "$SVC" 2>/dev/null || PATH=/command:$PATH s6-svstat "$SVC"; }

write_state() { # phase detail
  printf '{"phase":"%s","detail":"%s","ts":"%s"}\n' "$1" "$2" "$(date +%FT%T%z)" > "$STATE.tmp" && mv "$STATE.tmp" "$STATE"
}

do_down() {
  if api_up; then $S6 -d "$SVC"; fi
  # gufo mlocks ~100 GiB; release can take minutes, so poll up to 5 min.
  # On failure, diagnose: s6-marked-down + API still answering + serving
  # process root-owned and unsignalable == orphan only root can kill
  # (seen 2026-10-14: pid reparented to init, EPERM -> rc 3).
  for _ in $(seq 1 300); do api_up || break; sleep 1; done
  if api_up; then
    GPID=$(curl -s -m 2 http://127.0.0.1:8731/health >/dev/null 2>&1 && pgrep -f 'gufo serve' | head -1)
    if [ -n "${GPID:-}" ]; then
      PUSER=$(ps -o user= -p "$GPID" 2>/dev/null)
      if [ "$PUSER" != "$(id -un)" ] && ! kill -0 "$GPID" 2>/dev/null; then
        echo "hibernate: FAILED — gufo pid $GPID owned by '$PUSER', unsupervised by s6, EPERM for $(id -un). Needs root kill or pod restart (fix: run serve as hermes, or sudoers rule)."
        return 3
      fi
      # 2026-10-17: s6-marked-down but STILL answering after 5min — gufo (or
      # its graceful-shutdown handler) ignores SIGTERM; the serve process also
      # gets reparented to init during the wait. We own it, so escalate
      # directly: TERM 30s -> KILL. s6 keeps its down-mark and `up` respawns.
      echo "hibernate: SIGTERM ignored by pid $GPID ($PUSER), escalating"
      kill "$GPID" 2>/dev/null
      for _ in $(seq 1 30); do api_up || break; sleep 1; done
      if api_up; then
        kill -9 "$GPID" 2>/dev/null
        for _ in $(seq 1 120); do api_up || break; sleep 1; done
      fi
    fi
    api_up && { echo "hibernate: FAILED to stop gufo (still answering after escalation)"; return 1; }
  fi
  write_state down "${1:-manual}"
  echo "hibernate: gufo down; GPU + mlocked RAM released"
}

do_up() {
  local max=${1:-900}
  $S6 -u "$SVC"
  local waited=0
  while ! api_up; do
    (( waited >= max )) && { echo "hibernate: gufo not ready after ${max}s"; return 1; }
    sleep 5; waited=$((waited+5))
  done
  write_state up "${2:-manual}"
  echo "hibernate: gufo up after ~${waited}s"
}

case "${1:-status}" in
  status)
    PATH=/command:$PATH s6-svstat "$SVC" 2>&1
    api_up && echo "api: up" || echo "api: down"
    cat "$STATE" 2>/dev/null ;;
  down) do_down manual ;;
  up)   do_up "${2:-900}" manual ;;
  timed)
    MIN="${2:?timed needs MINUTES}"
    do_down "timed ${MIN}m"
    setsid bash -c "sleep $((MIN*60)); ./scripts/gufo_hibernate.sh up 900 'auto-after-${MIN}m'" \
      >>"$LOG_DIR/wake.log" 2>&1 < /dev/null &
    echo "hibernate: will auto-wake after ${MIN}m (log: $LOG_DIR/wake.log)" ;;
  run)
    shift
    [ $# -eq 0 ] && { echo "run needs a command"; exit 2; }
    # FULLY detach BEFORE do_down. The old order (do_down synchronously,
    # setsid only for _runwait) killed launches whenever the launching tick
    # session exited during the minutes-long gufo shutdown (3+ losses by
    # 2026-10-31: the tick's background process tree is cleaned up at
    # session end, killing the launcher mid-do_down before setsid).
    setsid bash -c "./scripts/gufo_hibernate.sh _runwait -- $*" \
      >>"$LOG_DIR/run.log" 2>&1 < /dev/null &
    echo "hibernate: launching detached (down+run+wake all in setsid pid $!), returns immediately (log: $LOG_DIR/run.log)" ;;
  _runwait)
    shift; [ "$1" = "--" ] && shift
    do_down "run: $*" || { ./scripts/gufo_hibernate.sh up 900 "auto-after-run-fail-down"; exit 1; }
    "$@"; rc=$?
    ./scripts/gufo_hibernate.sh up 900 "auto-after-run rc=$rc" ;;
  *) echo "usage: gufo_hibernate.sh {status|down|up [max_wait_s]|timed MINUTES|run CMD...}"; exit 2 ;;
esac
