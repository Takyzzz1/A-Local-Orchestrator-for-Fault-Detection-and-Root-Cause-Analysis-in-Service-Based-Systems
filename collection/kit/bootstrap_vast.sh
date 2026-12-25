#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DSB_COMMIT="6ecb09706140f8730b5385c08f1386c654c3c526"
DSB_URL="https://github.com/delimitrou/DeathStarBench.git"
WRK2_COMMIT="44a94c17d8e6a0bac8559b53da76848e430cb7a7"
WRK2_URL="https://github.com/giltene/wrk2.git"
DEV_DIR="${LOGRCA_DEV_DIR:-$ROOT/dev/bootstrap}"
HOTEL_DIR="$DEV_DIR/DeathStarBench/hotelReservation"
COMPOSE_OVERLAY="$ROOT/collection/kit/compose/observability.compose.yaml"
DRY_RUN=0
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=1

need() { command -v "$1" >/dev/null 2>&1 || { echo "missing required command: $1" >&2; exit 2; }; }
need git
need docker
docker compose version >/dev/null

source "$ROOT/collection/kit/tools/require_age.sh"
ensure_age

if [[ "$DRY_RUN" == 1 ]]; then
  printf 'DRY_RUN=1\ncommit=%s\ncompose=%s\noverlay=%s\n' "$DSB_COMMIT" "$HOTEL_DIR/docker-compose.yml" "$COMPOSE_OVERLAY"
  printf 'would create a Python venv and install pinned kit dependencies, clone %s into %s, pin checkout, pull pinned Pumba images, stage overlay support files, validate config, then run docker compose up -d --build\n' "$DSB_URL" "$DEV_DIR/DeathStarBench"
  exit 0
fi
[[ "$(uname -s)" == Linux ]] || { echo "Linux guest required" >&2; exit 2; }
need python3

mkdir -p "$DEV_DIR"
python3 -m venv "$DEV_DIR/.venv"
"$DEV_DIR/.venv/bin/python" -m pip install --disable-pip-version-check --no-input -r "$ROOT/collection/kit/requirements.txt"
if [[ ! -d "$DEV_DIR/DeathStarBench/.git" ]]; then
  git clone --filter=blob:none "$DSB_URL" "$DEV_DIR/DeathStarBench"
fi
git -C "$DEV_DIR/DeathStarBench" fetch --depth 1 origin "$DSB_COMMIT"
git -C "$DEV_DIR/DeathStarBench" checkout --detach "$DSB_COMMIT"
install -m 0644 "$ROOT/collection/kit/compose/prometheus.yml" "$HOTEL_DIR/prometheus.yml"
WRK2_DIR="$HOTEL_DIR/wrk2/src"
if [[ ! -d "$WRK2_DIR/.git" ]]; then
  git clone --filter=blob:none --recurse-submodules "$WRK2_URL" "$WRK2_DIR"
fi
git -C "$WRK2_DIR" fetch --depth 1 origin "$WRK2_COMMIT"
git -C "$WRK2_DIR" checkout --detach "$WRK2_COMMIT"
git -C "$WRK2_DIR" submodule update --init --recursive
install -m 0644 "$ROOT/collection/kit/tools/wrk2/Dockerfile" "$WRK2_DIR/LogRCA.Dockerfile"
install -m 0644 "$ROOT/collection/kit/tools/wrk2/hotel_routes.lua" "$WRK2_DIR/hotel_routes.lua"
docker pull ghcr.io/alexei-led/pumba:latest@sha256:11ed15538c7ec688628e2f53917d949e8c16418c146742731c3030ef276b6057
docker pull ghcr.io/alexei-led/stress-ng:0.20.01@sha256:6f5de54261666970ce98abb2d710b6337c44575cd31c5886c63745323a7c12a2
docker pull ghcr.io/alexei-led/pumba-alpine-nettools:latest@sha256:02a82ce2d64796dbf08fd1277c223eae5b9c9610337ddcb8417da01038cb43a6

PUMBA_STRESS_SOURCE="ghcr.io/alexei-led/stress-ng:0.20.01@sha256:6f5de54261666970ce98abb2d710b6337c44575cd31c5886c63745323a7c12a2"
PUMBA_STRESS_TAG="logrca/pumba-stress:0.22.02-local"
STRESS_BUILD="$DEV_DIR/pumba-stress-build"
mkdir -p "$STRESS_BUILD"
stress_cid="$(docker create "$PUMBA_STRESS_SOURCE")"
trap 'docker rm -f "$stress_cid" >/dev/null 2>&1 || true' EXIT
docker cp "$stress_cid:/cg-inject" "$STRESS_BUILD/cg-inject"
docker rm "$stress_cid" >/dev/null
trap - EXIT
docker build --pull=false --platform linux/amd64 -f "$ROOT/collection/kit/tools/pumba-stress/Dockerfile" -t "$PUMBA_STRESS_TAG" "$STRESS_BUILD"
docker image inspect --format '{{.Id}}' "$PUMBA_STRESS_TAG" > "$DEV_DIR/pumba-stress-image-id.txt"
echo "Pumba stress image built from static stress-ng 0.22.02; record image ID from $DEV_DIR/pumba-stress-image-id.txt in IMAGES.lock before smoke tests or preregistration."

docker compose --parallel 1 --project-name logrca-pilot --project-directory "$HOTEL_DIR" -f "$HOTEL_DIR/docker-compose.yml" -f "$COMPOSE_OVERLAY" config --quiet
docker compose --parallel 1 --project-name logrca-pilot --project-directory "$HOTEL_DIR" -f "$HOTEL_DIR/docker-compose.yml" -f "$COMPOSE_OVERLAY" up -d --build
docker compose --parallel 1 --project-name logrca-pilot --project-directory "$HOTEL_DIR" -f "$HOTEL_DIR/docker-compose.yml" -f "$COMPOSE_OVERLAY" build loadgen

for endpoint in http://127.0.0.1:16686/ http://127.0.0.1:9090/-/ready; do
  ready=0
  for _ in $(seq 1 90); do
    if curl --fail --silent --show-error "$endpoint" >/dev/null 2>&1; then ready=1; break; fi
    sleep 2
  done
  [[ "$ready" == 1 ]] || { echo "readiness failed: $endpoint" >&2; exit 1; }
done

docker image ls --digests --no-trunc
docker compose --project-name logrca-pilot --project-directory "$HOTEL_DIR" -f "$HOTEL_DIR/docker-compose.yml" -f "$COMPOSE_OVERLAY" ps
