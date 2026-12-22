#!/usr/bin/env bash
# Switchboard — Cloud Agent start (per-boot service bring-up).
#
# Runs on every boot. Starts the nested Docker daemon, brings up the data plane
# (Postgres + migrations + LiteLLM transport + router), waits for the router to
# report healthy, and populates the catalog if it is empty. Idempotent and safe
# to re-run.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

SUDO=""
if [ "$(id -u)" -ne 0 ]; then SUDO="sudo"; fi

echo "== ensure legacy iptables backend =="
$SUDO update-alternatives --set iptables /usr/sbin/iptables-legacy || true
$SUDO update-alternatives --set ip6tables /usr/sbin/ip6tables-legacy || true

echo "== start dockerd =="
if ! docker info >/dev/null 2>&1; then
  $SUDO dockerd >/tmp/dockerd.log 2>&1 &
  for _ in $(seq 1 30); do docker info >/dev/null 2>&1 && break; sleep 1; done
fi
$SUDO chmod 666 /var/run/docker.sock || true
docker info >/dev/null 2>&1 || { echo "FATAL: dockerd did not come up"; tail -20 /tmp/dockerd.log || true; exit 1; }

echo "== bring up the data plane =="
docker compose up -d --build db migrate transport router

echo "== wait for router health =="
ROUTER_PORT="$(grep -oP '^ROUTER_PORT=\K.*' .env 2>/dev/null || echo 4000)"
ok=0
for _ in $(seq 1 60); do
  if curl -fsS "http://localhost:${ROUTER_PORT}/health" >/dev/null 2>&1; then ok=1; break; fi
  sleep 2
done
if [ "$ok" -ne 1 ]; then
  echo "WARNING: router health not ready yet; recent logs:"
  docker compose logs --tail 30 router || true
else
  echo "router healthy on :${ROUTER_PORT}"
fi

echo "== populate catalog if empty (OpenRouter + Vercel need no keys) =="
# Best-effort. The router routes correctly off the static tier table even with
# an empty catalog, so a sync failure here is not fatal.
if [ -x .venv/bin/python ] && [ -f .env ]; then
  PW="$(grep -oP '^POSTGRES_PASSWORD=\K.*' .env || true)"
  PORT="$(grep -oP '^POSTGRES_PORT=\K.*' .env || echo 5439)"
  export SWITCHBOARD_DSN="postgresql://switchboard:${PW}@localhost:${PORT}/switchboard"
  n="$(.venv/bin/python -c "from switchboard import db; r=db.fetchone('SELECT count(*) AS n FROM endpoint WHERE enabled'); print(int(r['n']) if r else 0)" 2>/dev/null || echo 0)"
  if [ "${n:-0}" -eq 0 ]; then
    echo "  catalog empty — syncing"
    .venv/bin/python -m switchboard.catalog.sync >/tmp/catalog-sync.log 2>&1 \
      && echo "  catalog synced" \
      || echo "  catalog sync skipped/failed (non-fatal; see /tmp/catalog-sync.log)"
  else
    echo "  catalog already has ${n} endpoints"
  fi
fi

echo "start complete."
