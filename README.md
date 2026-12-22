# gpu-zoo-vllm-serving

Serving-engine configuration fixture (vLLM + Triton) for Swayashin `gpu-efficiency@1.0.0` live dev validation.

## Intentional anti-patterns
- `deploy/vllm-serve.yaml`: missing `enable_prefix_caching`, `enable_chunked_prefill`, `gpu_memory_utilization`, and `max_num_batched_tokens`.
- `scripts/launch-vllm.sh`: missing `--enable-prefix-caching`, `--enable-chunked-prefill`, and `--gpu-memory-utilization`.
- `triton/model_repository/embedder/config.pbtxt`: missing `dynamic_batching {}`.
- `src/serve_wrapper.py`: serving wrapper helper with deterministic CPU fallback latency for isolated benchmarking.

## Local commands
- `python3 bench.py`
- `python3 -m unittest discover -s tests`
