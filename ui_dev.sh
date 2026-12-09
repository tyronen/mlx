#!/bin/zsh

source .env.dev
export PYTHONPATH=$PWD:$PYTHONPATH
export REDIS_PORT="${REDIS_PORT:-6379}"

echo "🚀 Starting native redis-stack-server (no Docker)..."
./scripts/start_redis.sh || exit 1

# Cleanup on exit: shut down the local dev instance (keeps dump on disk).
trap 'redis-cli -p $REDIS_PORT shutdown nosave 2>/dev/null || true' EXIT

echo "✅ Redis is ready, starting Streamlit..."

# Start Streamlit locally (not in Docker)
# --group ui: syncs base deps (torch, transformers, datasets) + ui group
# (streamlit, torchvision, ...). The api group is excluded: it contains
# packages with native builds (webrtc-*) that don't compile on macOS.
uv run --group ui streamlit run ui/webserver.py --server.port=$PORT --server.address=0.0.0.0 --server.fileWatcherType=poll  --server.folderWatchBlacklist="torch"

# Streamlit exits on Ctrl-C; the EXIT trap above shuts Redis down.
echo "🛑 Streamlit exited (Redis shutdown via trap)."
