#!/usr/bin/env python3
import os
from pathlib import Path
import sys
from time import perf_counter
import platform
import statistics

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from threadpoolctl import threadpool_info, threadpool_limits

from src.data import ARTIFACTS, load_splits, select_gpu, write_json
from src.objectives import Adversarial, DRO


def time_calls(problem, duration):
    state = problem.start(0)
    problem.operator(state)
    samples = []
    start = perf_counter()
    while perf_counter() - start < duration or len(samples) < 4:
        tick = perf_counter()
        problem.operator(state)
        samples.append((perf_counter() - tick) * 1000)
    m = statistics.median(samples)
    return {"median_ms": m, "mean_ms": statistics.mean(samples),
            "p90_ms": sorted(samples)[int(.9 * (len(samples) - 1))],
            "calls": len(samples)}


def main():
    start = perf_counter()
    x, y = load_splits("beaver")["train"]
    gpu = select_gpu()
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
    os.environ["CUDA_CACHE_DISABLE"] = "1"
    rows, selection = {}, {}
    configurations = {"dro": DRO(x, y), "linear": Adversarial(x, y),
                      "mlp": Adversarial(x, y, "mlp")}
    for kind, problem in configurations.items():
        rows[kind] = []
        for threads in (1, 2, 4, 8, 16):
            with threadpool_limits(limits=threads):
                rows[kind].append({"device": "cpu", "threads": threads,
                                   **time_calls(problem, 0.24)})
    try:
        import torch
        assert torch.cuda.is_available()
        candidate = Adversarial(x, y, "mlp", device="cuda")
        state = candidate.start(0)
        from numpy.testing import assert_allclose
        with threadpool_limits(limits=2):
            assert_allclose(candidate.operator(state), configurations["mlp"].operator(state),
                            rtol=1e-10, atol=1e-12)
            rows["mlp"].append({"device": "cuda", "threads": 2, "gpu": gpu,
                                **time_calls(candidate, 0.9)})
        del candidate
        torch.cuda.empty_cache()
    except (AssertionError, RuntimeError) as error:
        print(f"GPU benchmark unavailable: {error}", flush=True)
    for kind, timings in rows.items():
        chosen = min(timings, key=lambda row: .7 * row["median_ms"] + .3 * row["p90_ms"])
        selection[kind] = {**chosen, "dtype": "float64"}
    result = {"platform": platform.platform(), "allowed_cpus": sorted(os.sched_getaffinity(0)),
              "threadpools": threadpool_info(), "candidates": rows, "selection": selection,
              "total_seconds": perf_counter() - start}
    write_json(ARTIFACTS / "device_benchmark.json", result)
    print(result["selection"], flush=True)


if __name__ == "__main__":
    main()
