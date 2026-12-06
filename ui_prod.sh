#!/bin/bash
# To be run on UI server (called by deploy.sh via ssh).
# Native flow: git pull code, uv sync env, redis via compose, UI via systemd.
set -e
export PATH="$HOME/.local/bin:$PATH"

APP_DIR="${APP_DIR:-$HOME/mlx}"
cd "$APP_DIR"

echo "📥 Pulling latest code..."
git pull

echo "📦 Syncing Python env (frozen lock)..."
uv sync --frozen --group ui

echo "🔴 Starting Redis..."
docker compose up -d redis

echo "🔄 Restarting UI service..."
systemctl --user daemon-reload
systemctl --user restart mlx-ui
systemctl --user status mlx-ui --no-pager
