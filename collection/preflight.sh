#!/usr/bin/env bash
set -euo pipefail
fail(){ echo "PREFLIGHT_FAIL: $*" >&2; exit 1; }
command -v nproc >/dev/null || fail "nproc missing"
command -v kubectl >/dev/null || fail "kubectl missing"
command -v curl >/dev/null || fail "curl missing"
command -v stress-ng >/dev/null || fail "stress-ng missing"
command -v age >/dev/null || fail "age missing"
command -v chronyc >/dev/null || command -v timedatectl >/dev/null || fail "NTP status tool missing"
CPUS=$(nproc)
(( CPUS >= 16 )) || fail "dedicated CPU count below 16: $CPUS"
if [[ -r /sys/fs/cgroup/cpu.max ]]; then read -r quota period </sys/fs/cgroup/cpu.max; [[ $quota == max ]] || (( quota * 100 / period >= 1600 )) || fail "cgroup CPU quota below 16 CPUs"
elif [[ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us ]]; then quota=$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us); period=$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us); (( quota < 0 || quota * 100 / period >= 1600 )) || fail "cgroup CPU quota below 16 CPUs"; fi
awk '/^MemAvailable:/ { if ($2 < 16777216) exit 1; found=1 } END { if (!found) exit 1 }' /proc/meminfo || fail "less than 16 GiB available RAM"
avail=$(df -PB1 . | awk 'NR==2{print $4}'); (( avail >= 53687091200 )) || fail "less than 50 GB free disk"
# Estimate steal from two 30-second samples.
read -r s1 i1 < <(awk '/^cpu /{print $9,$0;exit}' /proc/stat); sleep 30; read -r s2 i2 < <(awk '/^cpu /{print $9,$0;exit}' /proc/stat); ds=$((s2-s1)); total1=$(awk '{for(i=2;i<=9;i++)s+=$i;print s}' <<<"$i1"); total2=$(awk '{for(i=2;i<=9;i++)s+=$i;print s}' <<<"$i2"); dt=$((total2-total1)); (( dt>0 && ds*100/dt < 5 )) || fail "CPU steal >=5%"
kubectl wait --for=condition=Ready pod --all -A --timeout=120s >/dev/null || fail "Hotel pods not all Ready"
kubectl get --raw /api/v1/namespaces/monitoring/services/prometheus:9090/proxy/-/healthy >/dev/null || fail "Prometheus scrape endpoint unhealthy"
curl -fsS "${JAEGER_URL:-http://127.0.0.1:16686}/api/services" >/dev/null || fail "Jaeger not responding"
timedatectl show -p NTPSynchronized --value 2>/dev/null | grep -qx yes || chronyc tracking 2>/dev/null | grep -qi 'Leap status.*Normal' || fail "NTP not synchronized"
[[ -n "${LOG_SINK_CHECK_CMD:-}" ]] || fail "LOG_SINK_CHECK_CMD must verify log collection"
bash -lc "$LOG_SINK_CHECK_CMD" || fail "log collection check failed"
[[ -n "${HTTP_SMOKE_CMD:-}" ]] || fail "HTTP_SMOKE_CMD must run 2-minute no-fault smoke"
bash -lc "$HTTP_SMOKE_CMD" || fail "HTTP smoke failed"
[[ -n "${CPU_SMOKE_CMD:-}" ]] || fail "CPU_SMOKE_CMD must inject short CPU fault and verify >=0.8 core"
bash -lc "$CPU_SMOKE_CMD" || fail "CPU injection smoke failed"
[[ -n "${VAST_BALANCE_USD:-}" ]] || fail "VAST_BALANCE_USD must be supplied from authenticated balance check"
python - "$VAST_BALANCE_USD" "${ESTIMATED_COST_USD:-}" <<'PY'
import sys
b,c=map(float,sys.argv[1:]);
if b<c: raise SystemExit(f"PREFLIGHT_FAIL: insufficient Vast balance; need ${c-b:.2f} more")
PY
echo PREFLIGHT_PASS
