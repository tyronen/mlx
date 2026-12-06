#!/bin/bash
# Native deploy to the Lightsail UI server. No image build, no registry.
# One-time server setup (run manually once):
#   git clone <repo> ~/mlx
#   curl -LsSf astral.sh/uv/install.sh | sh
#   mkdir -p ~/.config/systemd/user && cp ~/mlx/ui/mlx-ui.service ~/.config/systemd/user/
#   systemctl --user enable --now mlx-ui && loginctl enable-linger $USER
# Afterwards, every deploy is just this script.
set -e
SERVER="lightsail"
APP_DIR="~/mlx"

echo "🔑 Syncing server env..."
scp .env.prod $SERVER:.env.prod

echo "📦 Syncing model/data files (incremental)..."
rsync -avz data/ $SERVER:$APP_DIR/data/

echo "📄 Syncing runner files..."
scp ui_prod.sh $SERVER:ui_prod.sh
scp docker-compose.yml $SERVER:$APP_DIR/docker-compose.yml

echo "🚀 Deploying to server..."
ssh $SERVER "./ui_prod.sh"
