#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p data
export FREEAI_MODEL="${FREEAI_MODEL:-data/model.bin}"
export FREEAI_PORT="${FREEAI_PORT:-8080}"
exec ./freeai-server
