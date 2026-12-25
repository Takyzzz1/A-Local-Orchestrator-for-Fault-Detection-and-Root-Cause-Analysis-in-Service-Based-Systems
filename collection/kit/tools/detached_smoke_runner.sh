#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT="${LOGRCA_DEV_DIR:-$ROOT/dev}/smoke-current"
HOTEL_DIR="${LOGRCA_HOTEL_DIR:-$ROOT/dev/DeathStarBench/hotelReservation}"
PYTHON="${LOGRCA_PYTHON:-$ROOT/dev/.venv/bin/python}"
mkdir -p "$OUT"
if [[ -f "$OUT/state.json" ]]; then
  status="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8")).get("status", ""))' "$OUT/state.json")"
  [[ "$status" == "done" ]] && { echo "already-complete:smoke"; exit 0; }
  [[ -z "$status" || "$status" == "fail-stop" ]] || { echo "refusing-smoke-state:$status" >&2; exit 3; }
fi
nohup bash -c '
  set -euo pipefail
  root="$1"; hotel="$2"; dev="$3"; python="$4"
  cd "$root"; export PYTHONPATH="$root" LOGRCA_HOTEL_DIR="$hotel" LOGRCA_DEV_DIR="$dev"
  "$python" "$root/collection/kit/tools/smoke_capture.py"
' _ "$ROOT" "$HOTEL_DIR" "${LOGRCA_DEV_DIR:-$ROOT/dev}" "$PYTHON" >"$OUT/runner.log" 2>&1 </dev/null &
echo "$!" > "$OUT/runner.pid"
echo "launched-smoke:pid=$!"
