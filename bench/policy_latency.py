"""GPU inference benchmark for the policies the Windows policy server hosts.

Measures action-chunk latency (CUDA events, warm-up excluded) for ACT and SmolVLA on the
SO-101 observation shape (6-D state, two 480x640 cameras) and compares inference variants:

    fp32       eager PyTorch, the default the policy server runs today
    tf32       TF32 tensor-core matmuls/convolutions
    bf16       bf16 autocast
    channels_last  NHWC memory layout for the ResNet backbone (ACT only)
    cudagraph  bf16 + the whole forward captured once as a CUDA Graph and replayed (ACT only)
    cudagraph_cl   cudagraph + channels_last
    nocache    SmolVLA without the prefix KV cache across flow-matching steps
    compile    torch.compile (needs Triton; reported as unavailable otherwise)

python -m bench.policy_latency --policy act
python -m bench.policy_latency --policy smolvla --variants fp32,bf16,nocache
python -m bench.policy_latency --policy act --batch-sizes 1,2,4,8 --variants bf16,cudagraph
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import platform
import statistics
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

STATE_DIM = 6
CAMERAS = ("front", "wrist")
IMAGE_SHAPE = (3, 480, 640)


@dataclass
class Result:
    policy: str
    variant: str
    batch: int
    mean_ms: float
    p50_ms: float
    p99_ms: float
    chunks_per_s: float
    actions_per_s: float
    peak_mem_mb: float
    note: str = ""


def time_cuda(fn: Callable[[], torch.Tensor], warmup: int, iters: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return times


def summarize(policy: str, variant: str, batch: int, horizon: int, times: list[float], note: str = "") -> Result:
    ordered = sorted(times)
    mean = statistics.fmean(times)
    return Result(
        policy=policy,
        variant=variant,
        batch=batch,
        mean_ms=round(mean, 3),
        p50_ms=round(ordered[len(ordered) // 2], 3),
        p99_ms=round(ordered[min(len(ordered) - 1, int(len(ordered) * 0.99))], 3),
        chunks_per_s=round(1000.0 * batch / mean, 1),
        actions_per_s=round(1000.0 * batch * horizon / mean, 1),
        peak_mem_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1),
        note=note,
    )


def fake_images(batch: int, device: str, names: tuple[str, ...] = CAMERAS) -> dict[str, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(0)
    return {
        f"observation.images.{name}": torch.rand((batch, *IMAGE_SHAPE), generator=generator).to(device)
        for name in names
    }


# ---------------------------------------------------------------- ACT


def build_act(device: str):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    features = {"observation.state": PolicyFeature(FeatureType.STATE, (STATE_DIM,))}
    features.update({f"observation.images.{n}": PolicyFeature(FeatureType.VISUAL, IMAGE_SHAPE) for n in CAMERAS})
    config = ACTConfig(
        input_features=features,
        output_features={"action": PolicyFeature(FeatureType.ACTION, (STATE_DIM,))},
        pretrained_backbone_weights=None,  # latency does not depend on the weights' values
        device=device,
    )
    return ACTPolicy(config).to(device).eval(), config.chunk_size


def act_variant(policy, variant: str, batch: int, device: str) -> tuple[Callable[[], torch.Tensor], str]:
    inputs = {"observation.state": torch.randn(batch, STATE_DIM, device=device), **fake_images(batch, device)}
    torch.backends.cuda.matmul.allow_tf32 = variant == "tf32"
    torch.backends.cudnn.allow_tf32 = variant == "tf32"

    if variant in ("fp32", "tf32"):
        return lambda: policy.predict_action_chunk(inputs), ""
    if variant == "bf16":

        def run():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return policy.predict_action_chunk(inputs)

        return run, ""
    if variant == "channels_last":
        model = copy.deepcopy(policy).to(memory_format=torch.channels_last)
        cl_inputs = {
            k: v.contiguous(memory_format=torch.channels_last) if v.dim() == 4 else v for k, v in inputs.items()
        }
        return lambda: model.predict_action_chunk(cl_inputs), "fp32, NHWC conv layout"
    if variant in ("cudagraph", "cudagraph_cl"):
        model = policy
        if variant == "cudagraph_cl":
            model = copy.deepcopy(policy).to(memory_format=torch.channels_last)
            inputs = {
                k: v.contiguous(memory_format=torch.channels_last) if v.dim() == 4 else v for k, v in inputs.items()
            }
        static = {key: value.clone() for key, value in inputs.items()}
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.inference_mode():
            for _ in range(3):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    model.predict_action_chunk(static)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), torch.inference_mode():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                static_out = model.predict_action_chunk(static)

        def replay():
            for key, value in inputs.items():  # a real server copies each new observation in
                static[key].copy_(value)
            graph.replay()
            return static_out

        layout = ", NHWC" if variant == "cudagraph_cl" else ""
        return replay, f"bf16{layout}; includes input copy into static buffers"
    if variant == "compile":
        compiled = torch.compile(policy.model, mode="max-autotune-no-cudagraphs")
        images = [inputs[f"observation.images.{n}"] for n in CAMERAS]

        def run():
            with torch.autocast("cuda", dtype=torch.bfloat16), torch.inference_mode():
                return compiled({**inputs, "observation.images": images})[0]

        return run, "bf16 + torch.compile"
    raise ValueError(f"Variant {variant!r} does not apply to ACT")


# ---------------------------------------------------------------- SmolVLA


def build_smolvla(device: str, use_cache: bool = True):
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base")
    policy.config.device = device
    policy.config.use_cache = use_cache
    policy = policy.to(device).eval()
    preprocess, _ = make_pre_post_processors(policy.config, pretrained_path="lerobot/smolvla_base")
    return policy, preprocess, policy.config.chunk_size


def smolvla_inputs(policy, preprocess, batch: int, device: str) -> dict:
    names = tuple(key.removeprefix("observation.images.") for key in policy.config.image_features)
    raw = {"observation.state": torch.randn(batch, STATE_DIM), "task": ["pick up the cube"] * batch}
    raw.update({key: value.cpu() for key, value in fake_images(batch, "cpu", names).items()})
    return preprocess(raw)


def smolvla_variant(
    policy, preprocess, variant: str, batch: int, device: str
) -> tuple[Callable[[], torch.Tensor], str]:
    inputs = smolvla_inputs(policy, preprocess, batch, device)
    torch.backends.cuda.matmul.allow_tf32 = variant == "tf32"
    note = f"{policy.config.num_steps} flow-matching steps, {len(policy.config.image_features)} cameras"

    def eager():
        policy.reset()
        return policy.predict_action_chunk(dict(inputs))

    if variant in ("fp32", "tf32", "nocache"):
        return eager, note
    if variant == "bf16":

        def run():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return eager()

        return run, note
    raise ValueError(f"Variant {variant!r} does not apply to SmolVLA")


# ---------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--policy", choices=["act", "smolvla"], required=True)
    parser.add_argument("--variants", default=None, help="Comma-separated; default depends on the policy")
    parser.add_argument("--batch-sizes", default="1")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--out", default="bench/results")
    args = parser.parse_args()

    device = "cuda"
    default = (
        "fp32,tf32,bf16,channels_last,cudagraph,cudagraph_cl,compile" if args.policy == "act" else "fp32,bf16,nocache"
    )
    variants = (args.variants or default).split(",")
    batches = [int(b) for b in args.batch_sizes.split(",")]

    results: list[Result] = []
    if args.policy == "act":
        policy, horizon = build_act(device)
    else:
        policy, preprocess, horizon = build_smolvla(device)

    for batch in batches:
        for variant in variants:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                if args.policy == "act":
                    fn, note = act_variant(policy, variant, batch, device)
                else:
                    policy.config.use_cache = variant != "nocache"
                    fn, note = smolvla_variant(policy, preprocess, variant, batch, device)
                ctx = contextlib.nullcontext() if variant.startswith("cudagraph") else torch.inference_mode()
                with ctx:
                    times = time_cuda(fn, args.warmup, args.iters)
                result = summarize(args.policy, variant, batch, horizon, times, note)
            except Exception as error:  # noqa: BLE001 - report and keep benchmarking the rest
                result = Result(args.policy, variant, batch, *([float("nan")] * 6), note=f"failed: {error!s:.120}")
            results.append(result)
            print(json.dumps(asdict(result)))

    env = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "os": platform.platform(),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.policy}.json"
    path.write_text(json.dumps({"env": env, "results": [asdict(r) for r in results]}, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
