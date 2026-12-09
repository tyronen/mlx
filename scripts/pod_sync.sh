#!/bin/bash
# Canonical way to (re)build the pod Python env. This is the ONLY command
# that should ever sync/install packages on a pod.
#
# Pod policy: the template's torch/torchvision/torchaudio/numpy are matched
# to the pod's driver/CUDA and vary pod to pod — uv must never touch them.
# The venv gets --system-site-packages so those imports resolve to system.
# (Verified: plain `uv run` auto-syncs and would pave over system torch,
# and `uv run` has no --no-install-package flag, so interactive shells also
# get UV_NO_SYNC=1 + a guarding uv() wrapper via init_pod.sh.)
set -e
cd "$(dirname "$0")/.."

if [ ! -d /workspace ] && [ -z "${RUNPOD_POD_ID:-}" ]; then
  echo "❌ pod_sync.sh is for RunPod pods only (no /workspace, no RUNPOD_POD_ID)." >&2
  echo "   On Mac use plain 'uv sync' — your torch comes from the lockfile." >&2
  exit 1
fi

if [ ! -f .venv/pyvenv.cfg ] || ! grep -q "system-site-packages *= *true" .venv/pyvenv.cfg 2>/dev/null; then
  echo "📦 Creating .venv with system site packages..."
  uv venv --clear --system-site-packages .venv
fi

echo "📦 Syncing pod env..."
uv sync --frozen --group ui --group api --group training \
  --no-install-package torch \
  --no-install-package torchvision \
  --no-install-package torchaudio \
  --no-install-package numpy

echo "✅ Pod env ready."
echo "   system torch: $(python3 -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'NOT FOUND in system python')"
echo "   venv torch resolves to: $(.venv/bin/python -c 'import torch; print(torch.__version__, torch.__file__)' 2>/dev/null || echo 'NOT FOUND')"
