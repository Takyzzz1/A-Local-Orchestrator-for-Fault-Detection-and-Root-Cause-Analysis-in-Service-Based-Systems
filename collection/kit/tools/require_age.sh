#!/usr/bin/env bash
set -euo pipefail

ensure_age() {
  if command -v age >/dev/null 2>&1; then
    age --version
    return 0
  fi

  if [[ "${LOGRCA_AGE_INSTALL:-auto}" == "disabled" ]]; then
    echo "missing required command: age (automatic installation disabled)" >&2
    return 2
  fi

  if command -v apt-get >/dev/null 2>&1 && [[ "$(id -u)" == "0" ]]; then
    apt-get update -y
    apt-get install -y age
  elif command -v apk >/dev/null 2>&1 && [[ "$(id -u)" == "0" ]]; then
    apk add --no-cache age
  else
    echo "missing required command: age; install it with the system package manager" >&2
    return 2
  fi

  command -v age >/dev/null 2>&1 || {
    echo "age installation completed without an age executable" >&2
    return 2
  }
  age --version
}
