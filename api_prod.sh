#!/bin/bash
export WHISPER_MODEL_NAME="openai/whisper-large-v3"
uv run --no-sync --group api python -m api.server