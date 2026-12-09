#!/bin/bash
# Native runner for the Streamlit UI: wait for Redis, then serve.
# Works for local staging AND prod (systemd calls this too).
# Run from anywhere; resolves the repo root from this script's location.
set -e
cd "$(dirname "$0")/.."

REDIS_HOST="${REDIS_HOST:-localhost}"
REDIS_PORT="${REDIS_PORT:-6379}"
PORT="${PORT:-80}"

echo "⏳ Waiting for Redis at $REDIS_HOST:$REDIS_PORT..."
until .venv/bin/python -c "import os,redis; redis.Redis(host=os.environ.get('REDIS_HOST','localhost'),port=int(os.environ.get('REDIS_PORT','6379'))).ping()" 2>/dev/null; do
    sleep 1
done

echo "✅ Redis is ready"
echo "🌐 Starting Streamlit on port $PORT..."
exec .venv/bin/python -m streamlit run ui/webserver.py --server.port="$PORT" --server.address=0.0.0.0
