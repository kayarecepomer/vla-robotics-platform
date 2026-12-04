"""Profile one ACT inference with torch.profiler: is it GPU-bound or launch-bound?

Prints wall time, summed GPU kernel time, kernel count and the top kernels, and writes a
Chrome/Perfetto trace to bench/results/act_trace.json.

python -m bench.profile_act
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from bench.policy_latency import CAMERAS, STATE_DIM, build_act, fake_images


def main() -> None:
    policy, _ = build_act("cuda")
    inputs = {"observation.state": torch.randn(1, STATE_DIM, device="cuda"), **fake_images(1, "cuda", CAMERAS)}
    with torch.inference_mode():
        for _ in range(20):
            policy.predict_action_chunk(inputs)
        torch.cuda.synchronize()
        runs = 20
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            start = time.perf_counter()
            for _ in range(runs):
                policy.predict_action_chunk(inputs)
            torch.cuda.synchronize()
            wall_ms = (time.perf_counter() - start) * 1000.0 / runs

    kernels = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    gpu_ms = sum(e.device_time for e in kernels) / 1000.0 / runs
    out = Path("bench/results")
    out.mkdir(parents=True, exist_ok=True)
    prof.export_chrome_trace(str(out / "act_trace.json"))
    summary = {
        "wall_ms_per_inference": round(wall_ms, 2),
        "gpu_kernel_ms_per_inference": round(gpu_ms, 2),
        "gpu_busy_fraction": round(gpu_ms / wall_ms, 3),
        "kernels_per_inference": len(kernels) // runs,
    }
    print(json.dumps(summary, indent=2))
    (out / "act_profile.json").write_text(json.dumps(summary, indent=2))
    print(prof.key_averages().table(sort_by="device_time_total", row_limit=12))


if __name__ == "__main__":
    main()
