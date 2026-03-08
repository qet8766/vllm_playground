#!/bin/bash
# Serve Qwen3.5-4B on a single GPU for pipeline testing
# Small enough for 1 GPU, large enough for meaningful output

vllm serve Qwen/Qwen3.5-4B \
  --port 5711 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --max-model-len 8192 \
  --max-num-seqs 64 \
  --enforce-eager \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --gpu-memory-utilization 0.95
