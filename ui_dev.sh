#!/bin/zsh

source .env.dev
export PYTHONPATH=$PWD:$PYTHONPATH

# Function to run docker compose with env file
docker_compose() {
    docker compose --env-file .env.dev "$@"
}

echo "🚀 Starting Redis with Docker Compose..."
docker_compose up -d redis || exit 1

# Wait for Redis to be ready (via the container's own redis-cli,
# so no host redis install is needed)
echo "⏳ Waiting for Redis to be ready..."
until docker_compose exec -T redis redis-cli ping > /dev/null 2>&1; do
    sleep 1
done

echo "✅ Redis is ready, starting Streamlit..."

# Start Streamlit locally (not in Docker)
# --group ui: syncs base deps (torch, transformers, datasets) + ui group
# (streamlit, torchvision, ...). The api group is excluded: it contains
# packages with native builds (webrtc-*) that don't compile on macOS.
uv run --group ui streamlit run ui/webserver.py --server.port=$PORT --server.address=0.0.0.0 --server.fileWatcherType=poll  --server.folderWatchBlacklist="torch"

# Cleanup on exit
echo "🛑 Shutting down Redis..."
docker_compose down
