#!/usr/bin/env bash
# Start llama-server with Gemma 4 12B (Q4_K_M) + its vision projector, OpenAI-compatible API on $PORT.
#   ./agentic/serve_gemma.sh                 # foreground
#   PORT=8093 CTX=32768 NGL=999 ./agentic/serve_gemma.sh &
# Env: LLAMA_SERVER (binary), GEMMA_DIR (folder with the .gguf files), QUANT (Q4_K_M | Q6_K), PORT, CTX, NGL
# GPU memory: ~8 GB for the Q4 weights + KV cache; CARLA needs ~6-7 GB more for a render with both cameras.
# NGL=0 runs on the CPU (slow, but lets you test the loop while the GPU is busy or unavailable).
set -euo pipefail
LLAMA_SERVER=${LLAMA_SERVER:-"/mnt/newdisk_lokman/Projects/VLM_LLM_VAD/scripts/Iteration 2/llama.cpp/build/bin/llama-server"}
HF=${HF_HOME:-$HOME/.cache/huggingface}/hub/models--unsloth--gemma-4-12b-it-GGUF/snapshots
QUANT=${QUANT:-Q4_K_M}
GEMMA_DIR=${GEMMA_DIR:-$(dirname "$(ls -t "$HF"/*/gemma-4-12b-it-$QUANT.gguf | head -1)")}
PORT=${PORT:-8093}
CTX=${CTX:-32768}
NGL=${NGL:-999}
[[ -f "$GEMMA_DIR/gemma-4-12b-it-$QUANT.gguf" ]] || { echo "model not found in $GEMMA_DIR" >&2; exit 1; }
if curl -s --max-time 1 "http://127.0.0.1:$PORT/health" >/dev/null; then echo "port $PORT already serving" >&2; exit 1; fi
echo "serving $GEMMA_DIR/gemma-4-12b-it-$QUANT.gguf on :$PORT (ctx $CTX, ngl $NGL)"
exec "$LLAMA_SERVER" -m "$GEMMA_DIR/gemma-4-12b-it-$QUANT.gguf" --mmproj "$GEMMA_DIR/mmproj-BF16.gguf" \
  --jinja -c "$CTX" -ngl "$NGL" --parallel 1 --port "$PORT" --threads 8
