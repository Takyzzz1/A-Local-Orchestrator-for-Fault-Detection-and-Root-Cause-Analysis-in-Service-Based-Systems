#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
if [[ $# != 3 ]]; then
  echo "usage: detached_runner.sh PLAN_JSON CAMPAIGN_DIR AGE_RECIPIENT_FILE" >&2
  exit 2
fi
PLAN="$(realpath "$1")"
OUT="$(realpath -m "$2")"
RECIPIENT="$(realpath "$3")"
PYTHON="${LOGRCA_PYTHON:-$ROOT/dev/.venv/bin/python}"
HOTEL_DIR="${LOGRCA_HOTEL_DIR:-$ROOT/dev/DeathStarBench/hotelReservation}"
CASE_ID="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["case_id"])' "$PLAN")"
[[ "$CASE_ID" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "invalid case ID" >&2; exit 2; }
STATE="$OUT/case-status/state.json"
LOCK="$OUT/case-status/locks/$CASE_ID.lock"
LOG="$OUT/logs/$CASE_ID.log"
mkdir -p "$(dirname "$STATE")" "$OUT/logs" "$(dirname "$LOCK")"

if [[ -f "$STATE" ]]; then
  status="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8")).get(sys.argv[2], {}).get("status", ""))' "$STATE" "$CASE_ID")"
  case "$status" in
    done-valid|done-invalid) echo "already-complete:$CASE_ID:$status"; exit 0 ;;
    "") ;;
    *) echo "refusing-nonterminal-state:$CASE_ID:$status" >&2; exit 3 ;;
  esac
fi
mkdir "$LOCK" 2>/dev/null || { echo "case-launch-lock-exists:$CASE_ID" >&2; exit 4; }

nohup bash -c '
  set -euo pipefail
  lock="$1"; root="$2"; hotel="$3"; python="$4"; plan="$5"; out="$6"; recipient="$7"
  trap '\''rmdir "$lock" 2>/dev/null || true'\'' EXIT
  cd "$root"
  export PYTHONPATH="$root" LOGRCA_HOTEL_DIR="$hotel"
  "$python" "$root/collection/kit/tools/detached_case.py" --plan "$plan" --out "$out" --recipient-file "$recipient"
' _ "$LOCK" "$ROOT" "$HOTEL_DIR" "$PYTHON" "$PLAN" "$OUT" "$RECIPIENT" >>"$LOG" 2>&1 </dev/null &
pid=$!
echo "$pid" > "$OUT/case-status/$CASE_ID.pid"
echo "launched:$CASE_ID:pid=$pid"
