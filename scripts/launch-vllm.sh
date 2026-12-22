#!/usr/bin/env bash
set -euo pipefail

exec python3 -m vllm.entrypoints.openai.api_server \
  --model "${MODEL_NAME:-meta-llama/Llama-3.1-8B-Instruct}" \
  --host 0.0.0.0 \
  --port "${PORT:-8000}" \
  --max-model-len 8192
