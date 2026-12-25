#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
DEV_DIR="${LOGRCA_DEV_DIR:-$ROOT/dev}"
BOOTSTRAP="$ROOT/collection/kit/bootstrap_vast.sh"
STATE="$DEV_DIR/bootstrap-state.json"
LOG="$DEV_DIR/bootstrap-run.log"
PYTHON="${LOGRCA_PYTHON:-python3}"
mkdir -p "$DEV_DIR"
if [[ -f "$STATE" ]]; then
  status="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8")).get("status", ""))' "$STATE")"
  [[ "$status" == "done" ]] && { echo "bootstrap-already-complete"; exit 0; }
  [[ "$status" == "running" ]] && { echo "bootstrap-already-running"; exit 3; }
fi
"$PYTHON" - "$STATE" <<'PY'
import json, os, sys, tempfile
p=sys.argv[1]; os.makedirs(os.path.dirname(p), exist_ok=True)
fd,tmp=tempfile.mkstemp(dir=os.path.dirname(p), prefix='.bootstrap-state-')
with os.fdopen(fd,'w',encoding='utf-8') as f: json.dump({'status':'running'}, f); f.write('\n'); f.flush(); os.fsync(f.fileno())
os.replace(tmp,p)
PY
nohup bash -c '
  set -euo pipefail
  root="$1"; dev="$2"; python="$3"; state="$4"; bootstrap="$5"
  cd "$root"; export PYTHONPATH="$root" LOGRCA_DEV_DIR="$dev"
  rc=0
  bash "$bootstrap" || rc=$?
  "$python" - "$state" "$rc" <<'"'"'PY'"'"'
import json, os, sys, tempfile
p=sys.argv[1]; rc=int(sys.argv[2]); status="done" if rc==0 else "fail-stop"
fd,tmp=tempfile.mkstemp(dir=os.path.dirname(p), prefix=".bootstrap-state-")
with os.fdopen(fd,"w",encoding="utf-8") as f: json.dump({"status":status,"exit_code":rc}, f, sort_keys=True); f.write("\n"); f.flush(); os.fsync(f.fileno())
os.replace(tmp,p)
PY
  exit "$rc"
' _ "$ROOT" "$DEV_DIR" "$PYTHON" "$STATE" "$BOOTSTRAP" >>"$LOG" 2>&1 </dev/null &
echo "$!" > "$DEV_DIR/bootstrap.pid"
echo "launched-bootstrap:pid=$!"
