#!/bin/bash
# Single rsync = single SSH handshake (~1s) instead of 13 (~18s).
# Plus ControlMaster reuses the connection across runs.
REMOTE="mlx:/workspace/mlx/"
SSH_OPTS="-o ControlMaster=auto -o ControlPath=/tmp/ssh-%r@%h:%p -o ControlPersist=60s"

shopt -s nullglob
sources=(
    *.sh
    pyproject.toml
    uv.lock
    check_gpu.py
    scripts
    api
    common
    models
    training
    ui
    data/*.json
    data/hn_predict
    data/msmarco_search
    data/*.rdb
)

rsync -vrt --relative --exclude='__pycache__' --exclude='.DS_Store' \
    -e "ssh $SSH_OPTS" "${sources[@]}" "$REMOTE"