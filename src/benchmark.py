"""Run from any cwd: /path/to/.venv/bin/python -m src.benchmark (repo on PYTHONPATH).

From the repository: python -m src.benchmark
Writes CPU-only artifacts; no dataset or original GPU benchmark is accessed.
"""

import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time

import numpy as np
import torch

from .inference import CPUInference, ROOT


def run_benchmark() -> dict:
    torch.manual_seed(42)
    engine = CPUInference(cpu_threads=4)
    tensor = torch.randn(1, 3, 192, 256, device="cpu", dtype=torch.float32)
    latencies = []
    with torch.inference_mode():
        for _ in range(10):
            engine.model(tensor)
        for _ in range(50):
            start = time.perf_counter()
            outputs = engine.model(tensor)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            latencies.append(elapsed_ms)
    assert isinstance(outputs, list) and len(outputs) == 1
    assert outputs[0].shape == (1, 1, 192, 256)
    assert outputs[0].device.type == "cpu" and outputs[0].dtype == torch.float32
    assert torch.isfinite(outputs[0]).all()
    mean_ms = statistics.mean(latencies)
    cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8")
    cpu_model = next((line.split(":", 1)[1].strip() for line in cpuinfo.splitlines()
                      if line.startswith("model name")), platform.processor())
    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "model-only forward; excludes load, preprocessing, sigmoid, threshold, resize",
        "device": "cpu", "precision": "FP32", "batch_size": 1,
        "input_shape": list(tensor.shape), "seed": 42,
        "warmup_iterations": 10, "measurement_iterations": 50,
        "timer": "time.perf_counter", "cpu_threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "model_parameters": sum(p.numel() for p in engine.model.parameters()),
        "weight_size_bytes": engine.weights_path.stat().st_size,
        "weights_sha256": hashlib.sha256(engine.weights_path.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(engine.config_path.read_bytes()).hexdigest(),
        "latency_ms": {
            "mean": mean_ms, "median": statistics.median(latencies),
            "std": statistics.pstdev(latencies),
            "p95": float(np.percentile(latencies, 95, method="linear")),
            "min": min(latencies), "max": max(latencies),
        },
        "std_definition": "population standard deviation (ddof=0)",
        "p95_definition": "numpy percentile, linear interpolation",
        "equivalent_fps": 1000.0 / mean_ms,
        "environment": {
            "cpu_model": cpu_model, "logical_cpus": os.cpu_count(),
            "platform": platform.platform(), "kernel": platform.release(),
            "machine": platform.machine(), "python": sys.version,
            "python_executable": sys.executable,
            **{name: importlib.metadata.version(name)
               for name in ("torch", "torchvision", "timm", "Pillow", "numpy")},
            "mkldnn_enabled": torch.backends.mkldnn.enabled,
            "torch_build_config": torch.__config__.show(),
        },
        "limitations": [
            "Single local WSL run; latency varies with host load, power and temperature.",
            "Synthetic input only; no dataset evaluation or end-to-end app timing.",
            "Equivalent FPS is reciprocal mean latency, not measured application throughput.",
        ],
        "latencies_ms": latencies,
    }
    return result


def main() -> None:
    result = run_benchmark()
    docs = ROOT / "docs"
    with (docs / "cpu_inference_benchmark.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["iteration", "model_only_latency_ms"])
        writer.writerows(enumerate(result["latencies_ms"], start=1))
    (docs / "cpu_benchmark.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: result[key] for key in (
        "latency_ms", "equivalent_fps", "cpu_threads", "model_parameters", "weight_size_bytes",
    )}, indent=2))


if __name__ == "__main__":
    main()
