"""Where does a policy-server request spend its time? End-to-end breakdown over ZeroMQ on localhost.

Runs the real wire format (bridge.policy_protocol) and the real LeRobotPolicy code path from
vla.policies against an ACT checkpoint saved to a temp dir, and times each stage:

    client encode (JPEG) -> transport -> server decode -> preprocess -> GPU forward -> postprocess -> reply

python -m bench.server_roundtrip
python -m bench.server_roundtrip --encoding raw --dtype bf16
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch
import zmq

from bench.policy_latency import STATE_DIM, build_act
from bridge.policy_protocol import ActionChunk, Observation

STAGES = ("decode", "preprocess", "forward", "postprocess")


def save_act_checkpoint(directory: Path) -> None:
    from lerobot.policies.factory import make_pre_post_processors

    policy, _ = build_act("cuda")
    stats = {
        "observation.state": {"mean": torch.zeros(STATE_DIM), "std": torch.ones(STATE_DIM)},
        "action": {"mean": torch.zeros(STATE_DIM), "std": torch.ones(STATE_DIM)},
    }
    for name in ("front", "wrist"):
        stats[f"observation.images.{name}"] = {"mean": torch.full((3, 1, 1), 0.5), "std": torch.full((3, 1, 1), 0.25)}
    pre, post = make_pre_post_processors(policy.config, dataset_stats=stats)
    policy.save_pretrained(directory)
    pre.save_pretrained(directory)
    post.save_pretrained(directory)


class TimedPolicy:
    """vla.policies.LeRobotPolicy.predict_chunk, split into timed stages."""

    def __init__(self, path: str, dtype: str, cuda_graph: bool, cpu_preprocess: bool):
        from vla.policies import LeRobotPolicy

        self.inner = LeRobotPolicy(path, cuda_graph=cuda_graph, bf16=dtype == "bf16")
        self.cpu_preprocess = cpu_preprocess
        self.stages: dict[str, list[float]] = {stage: [] for stage in STAGES}

    def legacy_batch(self, observation: Observation) -> dict:
        """The policy server's original path: uint8 -> float32 on the CPU, then upload."""
        torch_ = self.inner.torch
        batch = {"observation.state": torch_.from_numpy(observation.state).float()[None], "task": observation.task}
        for name, image in observation.images.items():
            batch[f"observation.images.{name}"] = torch_.from_numpy(image).permute(2, 0, 1).float()[None] / 255.0
        return self.inner.preprocess(batch)

    def handle(self, frames: list[bytes]) -> np.ndarray:
        torch_ = self.inner.torch
        t0 = time.perf_counter()
        observation = Observation.from_frames(frames)
        t1 = time.perf_counter()
        batch = self.legacy_batch(observation) if self.cpu_preprocess else self.inner.to_batch(observation)
        torch_.cuda.synchronize()
        t2 = time.perf_counter()
        chunk = self.inner.run_model(batch)
        torch_.cuda.synchronize()
        t3 = time.perf_counter()
        actions = self.inner.postprocess(chunk)[0].float().cpu().numpy()
        t4 = time.perf_counter()
        for stage, (a, b) in zip(STAGES, [(t0, t1), (t1, t2), (t2, t3), (t3, t4)], strict=True):
            self.stages[stage].append((b - a) * 1000.0)
        return actions


def serve(policy: TimedPolicy, socket: zmq.Socket, n: int) -> None:
    for _ in range(n):
        frames = socket.recv_multipart()
        start = time.perf_counter()
        actions = policy.handle(frames)
        server_ms = (time.perf_counter() - start) * 1000.0
        socket.send_multipart(ActionChunk(actions=actions, server_ms=server_ms).to_frames())


def stats(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "mean": round(statistics.fmean(values), 2),
        "p50": round(ordered[len(ordered) // 2], 2),
        "p99": round(ordered[min(len(ordered) - 1, int(len(ordered) * 0.99))], 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--encoding", choices=["jpeg", "raw"], default="jpeg")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--cpu-preprocess", action="store_true", help="Original server path (float on CPU)")
    parser.add_argument("--name", default=None, help="Result file name")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--out", default="bench/results")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        save_act_checkpoint(Path(tmp))
        policy = TimedPolicy(tmp, args.dtype, args.cuda_graph, args.cpu_preprocess)

    total = args.warmup + args.iters
    context = zmq.Context.instance()
    server = context.socket(zmq.REP)
    port = server.bind_to_random_port("tcp://127.0.0.1")
    thread = threading.Thread(target=serve, args=(policy, server, total), daemon=True)
    thread.start()

    client = context.socket(zmq.REQ)
    client.connect(f"tcp://127.0.0.1:{port}")
    rng = np.random.default_rng(0)
    # A smooth synthetic frame compresses like a camera image; pure noise would not.
    yy, xx = np.mgrid[0:480, 0:640]
    base = np.stack([(xx // 3) % 256, (yy // 2) % 256, ((xx + yy) // 4) % 256], axis=-1).astype(np.uint8)
    encode_ms, rtt_ms, server_ms, payload_kb = [], [], [], []
    for i in range(total):
        noise = rng.integers(0, 8, base.shape, dtype=np.uint8)
        observation = Observation(
            state=rng.standard_normal(STATE_DIM).astype(np.float32),
            images={"front": base + noise, "wrist": base[::-1].copy() + noise},
            task="pick up the cube",
            seq=i,
        )
        t0 = time.perf_counter()
        frames = observation.to_frames(encoding=args.encoding)
        t1 = time.perf_counter()
        client.send_multipart(frames)
        reply = ActionChunk.from_frames(client.recv_multipart())
        t2 = time.perf_counter()
        if i >= args.warmup:
            encode_ms.append((t1 - t0) * 1000.0)
            rtt_ms.append((t2 - t1) * 1000.0)
            server_ms.append(reply.server_ms)
            payload_kb.append(sum(len(f) for f in frames) / 1024)
    thread.join()
    client.close()
    server.close()

    server_stages = {stage: stats(values[args.warmup :]) for stage, values in policy.stages.items()}
    transport = [rtt - srv for rtt, srv in zip(rtt_ms, server_ms, strict=True)]
    report = {
        "config": {
            "encoding": args.encoding,
            "dtype": args.dtype,
            "cuda_graph": args.cuda_graph,
            "cpu_preprocess": args.cpu_preprocess,
            "warmup": args.warmup,
            "iters": args.iters,
            "gpu": torch.cuda.get_device_name(0),
        },
        "payload_kb": round(statistics.fmean(payload_kb), 1),
        "client_encode_ms": stats(encode_ms),
        "transport_ms": stats(transport),
        "server_stages_ms": server_stages,
        "round_trip_ms": stats(rtt_ms),
        "end_to_end_ms": stats([e + r for e, r in zip(encode_ms, rtt_ms, strict=True)]),
    }
    print(json.dumps(report, indent=2))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = args.name or f"roundtrip_{args.encoding}_{args.dtype}"
    (out / f"{name}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
