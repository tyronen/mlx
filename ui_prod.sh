#!/bin/bash
# Run on the GPU pod (code arrives via copyfiles.sh rsync). 
# Leaves the pod template's torch/numpy alone: the venv gets
# --system-site-packages and uv skips the torch stack, so `import torch`
# resolves to the system CUDA build.
set -e
export PATH="$HOME/.local/bin:/opt/redis-stack/bin:$PATH"

if [ -d /workspace/mlx ]; then
  APP_DIR="/workspace/mlx"
else
  APP_DIR="${APP_DIR:-$HOME/mlx}"
fi
cd "$APP_DIR"

# Server secrets (PORT, ...). Optional: copy a .env.prod next to this script.
if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi
export REDIS_HOST="${REDIS_HOST:-localhost}"
export REDIS_PORT="${REDIS_PORT:-6379}"
export PORT="${PORT:-80}"

echo "📦 Syncing pod env..."
./scripts/pod_sync.sh

echo "🔴 Starting Redis..."
./scripts/start_redis.sh

./ui/prod_runner.sh
