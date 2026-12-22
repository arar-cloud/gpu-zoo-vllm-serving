"""Serving config loader and request-batch scoring wrapper."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_serving_config_flags() -> dict[str, bool]:
    """Read vLLM and Triton config files and report optimization flags."""
    yaml_text = (ROOT / "deploy" / "vllm-serve.yaml").read_text(encoding="utf-8")
    sh_text = (ROOT / "scripts" / "launch-vllm.sh").read_text(encoding="utf-8")
    pbtxt_text = (ROOT / "triton" / "model_repository" / "embedder" / "config.pbtxt").read_text(encoding="utf-8")
    return {
        "yaml_prefix_caching": "enable_prefix_caching" in yaml_text,
        "yaml_chunked_prefill": "enable_chunked_prefill" in yaml_text,
        "yaml_gpu_mem_util": "gpu_memory_utilization" in yaml_text,
        "sh_prefix_caching": "--enable-prefix-caching" in sh_text,
        "triton_dynamic_batching": "dynamic_batching" in pbtxt_text,
    }


def _simulate_unbatched_dispatch(tokens: list[float], steps: int = 500) -> list[float]:
    flags = load_serving_config_flags()
    overhead_factor = 1 if (flags["yaml_prefix_caching"] and flags["triton_dynamic_batching"]) else 120
    out: list[float] = []
    for t in tokens:
        weight = 0.0
        for _ in range(overhead_factor):
            acc = 0.0
            for k in range(1, steps + 1):
                acc += 1.0 / (k * k + 1.0)
            weight = acc
        out.append(round(float(t) * weight, 6))
    return out


def serve_batch(tokens: list[float]) -> list[float]:
    """Dispatch an inference batch honoring serving-engine optimization flags."""
    return _simulate_unbatched_dispatch(tokens)
