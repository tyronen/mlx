#!/bin/bash
# Start native Redis 8 (no Docker, no modules).
# KNN search uses built-in VectorSets (VADD/VSIM).
# Works on Mac (brew) and Ubuntu/RunPod (apt). Idempotent: exits 0 if already up.
# Run from anywhere; resolves the repo root from this script's location.
set -e
cd "$(dirname "$0")/.."

REDIS_HOST="${REDIS_HOST:-localhost}"
REDIS_PORT="${REDIS_PORT:-6379}"
# Fresh dir on purpose: RDB dumps written by redis-stack 7.x contain RediSearch
# module data that plain Redis 8 refuses to load. Index is rebuilt via
# training/msmarco_search/store_documents.py instead of shipped as a dump.
REDIS_DIR="${REDIS_DIR:-$PWD/data/redis}"
DBFILE="redis_dump.rdb"

if command -v redis-cli >/dev/null 2>&1 && redis-cli -h "$REDIS_HOST" -p "$REDIS_PORT" ping >/dev/null 2>&1; then
  echo "✅ Redis already running at $REDIS_HOST:$REDIS_PORT"
  exit 0
fi

# Locate a Redis 8+ server binary (7.x lacks VectorSets).
SERVER=""
for candidate in "$(command -v redis-server 2>/dev/null)" /opt/redis-stack/bin/redis-server; do
  [ -n "$candidate" ] && [ -x "$candidate" ] || continue
  if "$candidate" --version 2>/dev/null | grep -Eq "v=([8-9]|[1-9][0-9])\."; then
    SERVER="$candidate"
    break
  fi
done

if [ -z "$SERVER" ]; then
  echo "❌ redis-server 8+ not found." >&2
  echo "" >&2
  echo "Install it natively (no Docker needed):" >&2
  echo "  Mac:    brew install redis" >&2
  echo "  Ubuntu: ./scripts/install_redis_ubuntu.sh  (also runs in init_pod.sh on RunPod)" >&2
  echo "Note: redis-stack-server 7.x is NOT enough (no VectorSets)." >&2
  exit 1
fi

mkdir -p "$REDIS_DIR"

echo "🚀 Starting $("$SERVER" --version) on port $REDIS_PORT (dir=$REDIS_DIR)..."
# --daemonize yes: no systemd needed (RunPod containers don't have it).
"$SERVER" \
  --port "$REDIS_PORT" \
  --dir "$REDIS_DIR" \
  --dbfilename "$DBFILE" \
  --logfile "$REDIS_DIR/redis.log" \
  --daemonize yes

echo "⏳ Waiting for Redis at $REDIS_HOST:$REDIS_PORT..."
for _ in $(seq 1 15); do
  if redis-cli -h "$REDIS_HOST" -p "$REDIS_PORT" ping >/dev/null 2>&1; then
    echo "✅ Redis is ready"
    exit 0
  fi
  sleep 1
done

echo "❌ Redis did not start. Check $REDIS_DIR/redis.log" >&2
exit 1
