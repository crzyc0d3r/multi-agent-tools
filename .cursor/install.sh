#!/usr/bin/env bash
# Switchboard — Cloud Agent install (repository bootstrap).
#
# Idempotent. Runs after the repo is checked out and prepares everything a fresh
# agent needs to run the stack:
#   1. system packages: Docker + Compose, Python 3.13 (host-side CLI/tests)
#   2. legacy iptables backend (nested Docker bridge forwarding needs it)
#   3. a Python 3.13 virtualenv with the router + harness dependencies
#   4. a .env with generated dev secrets (only the four that cannot be empty)
#   5. pre-pulled/-built Docker images so the first `start` boots quickly
#
# Provider API keys are intentionally left empty: the OpenRouter and Vercel
# catalog sources need none, so the data plane and the catalog run with zero
# credentials. Fill .env later only if you want to dispatch real completions.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# sudo is a no-op passthrough when already root.
SUDO=""
if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi

echo "== [1/5] system packages =="
export DEBIAN_FRONTEND=noninteractive
$SUDO apt-get update -qq
$SUDO apt-get install -y -qq \
  software-properties-common ca-certificates curl \
  docker.io docker-compose-v2 docker-buildx
# Python 3.13 is not in the Noble repos; deadsnakes provides it.
if ! command -v python3.13 >/dev/null 2>&1; then
  $SUDO add-apt-repository -y ppa:deadsnakes/ppa
  $SUDO apt-get update -qq
fi
$SUDO apt-get install -y -qq python3.13 python3.13-venv python3.13-dev

echo "== [2/5] legacy iptables (nested Docker bridge forwarding) =="
# Docker 29 on Ubuntu 24.04 in a nested VM cannot install its nftables rules,
# which silently drops container-to-container traffic (Postgres becomes
# unreachable from the router). The legacy backend fixes it.
$SUDO update-alternatives --set iptables /usr/sbin/iptables-legacy || true
$SUDO update-alternatives --set ip6tables /usr/sbin/ip6tables-legacy || true
# Let the runtime user reach the Docker socket without sudo.
$SUDO groupadd -f docker
$SUDO usermod -aG docker "$(id -un)" || true

echo "== [3/5] Python 3.13 virtualenv =="
if [ ! -x .venv/bin/python ]; then
  python3.13 -m venv .venv
fi
# shellcheck disable=SC1091
. .venv/bin/activate
pip install --quiet --upgrade pip
pip install --quiet -r requirements-dev.txt -r requirements-harness.txt

echo "== [4/5] .env with generated dev secrets =="
if [ ! -f .env ]; then
  cp .env.example .env
  python - <<'PY'
import re, secrets, pathlib
p = pathlib.Path(".env")
t = p.read_text()
def setv(t, k, v): return re.sub(rf"(?m)^{k}=.*$", f"{k}={v}", t)
t = setv(t, "POSTGRES_PASSWORD", secrets.token_urlsafe(24))
t = setv(t, "LITELLM_SALT_KEY", secrets.token_urlsafe(48))         # Door 3: generate once
t = setv(t, "LITELLM_MASTER_KEY", "sk-" + secrets.token_urlsafe(32))
t = setv(t, "LITELLM_EVAL_KEY", "sk-" + secrets.token_urlsafe(32))  # separate eval key
p.write_text(t)
print("  generated .env (POSTGRES_PASSWORD, LITELLM_SALT_KEY, LITELLM_MASTER_KEY, LITELLM_EVAL_KEY)")
PY
else
  echo "  .env already present — left untouched"
fi

echo "== [5/5] pre-pull / build Docker images =="
# Best-effort: warm the image cache so the first `start` is fast. Runs a
# throwaway dockerd only for the duration of the pull/build. Never fatal —
# start.sh will pull/build on boot if this is skipped.
if ! docker info >/dev/null 2>&1; then
  $SUDO dockerd >/tmp/dockerd-install.log 2>&1 &
  DOCKERD_PID=$!
  for _ in $(seq 1 30); do docker info >/dev/null 2>&1 && break; sleep 1; done
else
  DOCKERD_PID=""
fi
if docker info >/dev/null 2>&1; then
  $SUDO chmod 666 /var/run/docker.sock || true
  docker compose pull db transport || true
  docker compose build router || true
else
  echo "  dockerd unavailable during install — start.sh will pull/build on boot"
fi
if [ -n "${DOCKERD_PID:-}" ]; then
  $SUDO kill "$DOCKERD_PID" >/dev/null 2>&1 || true
fi

echo "install complete."
