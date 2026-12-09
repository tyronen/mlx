#!/bin/bash
# Install plain Redis 8 natively on Ubuntu/Debian (RunPod pods).
# No Docker, no DinD. Requires root (default on RunPod).
#
# Redis 8 is all we need: KNN vector search is built in via VectorSets
# (VADD/VSIM) — the old redis-stack-server module bundle is obsolete, and
# Redis's legacy /debian apt repo is dead (403 on noble).
set -e

# Repair state left by the old installer (dead /debian repo entry).
rm -f /etc/apt/sources.list.d/redis.list

if command -v redis-server >/dev/null 2>&1 && redis-server --version | grep -Eq "v=([8-9]|[1-9][0-9])\."; then
  echo "✅ redis-server already installed: $(redis-server --version)"
  exit 0
fi

echo "📦 Installing Redis 8 via Redis apt repo..."
apt-get update
apt-get install -y curl ca-certificates lsb-release gnupg

mkdir -p /usr/share/keyrings
curl -fsSL https://packages.redis.io/gpg | gpg --dearmor -o /usr/share/keyrings/redis-archive-keyring.gpg
chmod 644 /usr/share/keyrings/redis-archive-keyring.gpg

CODENAME="$(lsb_release -cs 2>/dev/null || echo noble)"
echo "deb [signed-by=/usr/share/keyrings/redis-archive-keyring.gpg] https://packages.redis.io/deb ${CODENAME} main" \
  > /etc/apt/sources.list.d/redis.list

apt-get update
apt-get install -y redis-server redis-tools

echo "✅ Installed: $(redis-server --version)"
