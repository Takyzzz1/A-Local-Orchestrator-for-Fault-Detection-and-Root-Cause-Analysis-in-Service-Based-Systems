#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
if [[ $# < 3 || $# > 4 ]]; then
  echo "usage: detached_dev_runner.sh CASE_ID FAULT DEV_DIR [SERVICE]" >&2
  exit 2
fi
CASE_ID="$1"; FAULT="$2"; OUT="$(realpath -m "$3/fault-smoke")"
SERVICE="${4:-geo}"
[[ "$CASE_ID" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "invalid case ID" >&2; exit 2; }
[[ "$FAULT" =~ ^(CPU|MEM|DELAY|LOSS)$ ]] || { echo "invalid DEV fault" >&2; exit 2; }
PYTHON="${LOGRCA_PYTHON:-$ROOT/dev/.venv/bin/python}"
HOTEL_DIR="${LOGRCA_HOTEL_DIR:-$ROOT/dev/DeathStarBench/hotelReservation}"
STATE="$OUT/case-status/state.json"; LOCK="$OUT/case-status/locks/$CASE_ID.lock"
LOG="$OUT/logs/$CASE_ID.log"
mkdir -p "$(dirname "$STATE")" "$(dirname "$LOCK")" "$OUT/logs"
if [[ -f "$STATE" ]]; then
  status="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8")).get(sys.argv[2], {}).get("status", ""))' "$STATE" "$CASE_ID")"
  case "$status" in
    done) echo "already-complete:$CASE_ID"; exit 0 ;;
    "") ;;
    *) echo "refusing-nonterminal-state:$CASE_ID:$status" >&2; exit 3 ;;
  esac
fi
mkdir "$LOCK" 2>/dev/null || { echo "case-launch-lock-exists:$CASE_ID" >&2; exit 4; }
nohup bash -c '
  set -euo pipefail
  lock="$1"; root="$2"; hotel="$3"; python="$4"; out="$5"; id="$6"; fault="$7"; service="$8"
  trap '\''rmdir "$lock" 2>/dev/null || true'\'' EXIT
  cd "$root"; export PYTHONPATH="$root" LOGRCA_HOTEL_DIR="$hotel" LOGRCA_DEV_DIR="$(dirname "$out")"
  "$python" "$root/collection/kit/tools/dev_fault_smoke.py" --case-id "$id" --fault "$fault" --service "$service"
' _ "$LOCK" "$ROOT" "$HOTEL_DIR" "$PYTHON" "$OUT" "$CASE_ID" "$FAULT" "$SERVICE" >>"$LOG" 2>&1 </dev/null &
echo "$!" > "$OUT/case-status/$CASE_ID.pid"
echo "launched-dev:$CASE_ID:$FAULT"
