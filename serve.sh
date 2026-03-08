#!/bin/bash
# Serve Qwen3.5-122B-A10B-FP8 on 7x RTX 5090
# Model: ~122GB FP8 weights (some layers bfloat16)
#
# TP must divide 64 (linear_num_value_heads): valid TP = 1, 2, 4, 8...
# TP=2, PP=3 → 6 GPUs → ~20GB weights/GPU, ~8GB for KV cache
# --enforce-eager: skip CUDA graph compilation (times out on Blackwell)

export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800  # 30 min for first-request warmup

vllm serve Qwen/Qwen3.5-122B-A10B-FP8 \
  --port 8000 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 3 \
  --max-model-len 32768 \
  --max-num-seqs 64 \
  --enforce-eager \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --gpu-memory-utilization 0.95
