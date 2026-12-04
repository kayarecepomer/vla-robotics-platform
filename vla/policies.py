"""Policies the Windows policy server can host, behind one ``predict_chunk`` interface."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from bridge.policy_protocol import Observation


class ChunkPolicy(Protocol):
    def predict_chunk(self, observation: Observation) -> np.ndarray:
        """Return a [horizon, 6] array of joint targets."""


class HoldPolicy:
    """Repeats the current joint state. Use it to measure bridge latency with the real arm safely."""

    def __init__(self, horizon: int = 10):
        self.horizon = horizon

    def predict_chunk(self, observation: Observation) -> np.ndarray:
        return np.repeat(observation.state[None, :].astype(np.float32), self.horizon, axis=0)


class LeRobotPolicy:
    """A checkpoint trained with ``lerobot-train`` (ACT, Diffusion Policy, SmolVLA, ...).

    Uses the processor pipeline API from LeRobot 0.4+, where normalization and tokenization
    live in pre/post-processors saved next to the checkpoint.
    """

    def __init__(self, path: str, device: str = "cuda", cuda_graph: bool = False, bf16: bool = False):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        config = PreTrainedConfig.from_pretrained(path)
        config.device = device
        self.policy = get_policy_class(config.type).from_pretrained(path, config=config).to(device).eval()
        self.preprocess, self.postprocess = make_pre_post_processors(config, pretrained_path=path)
        self.device = device
        self.torch = torch
        self.bf16 = bf16 and device.startswith("cuda")
        self.cuda_graph = cuda_graph and device.startswith("cuda")
        self._graph = None

    def to_batch(self, observation: Observation) -> dict:
        """Upload uint8 frames and convert to float on the GPU: 4x fewer bytes over PCIe, no CPU float pass."""
        torch = self.torch
        batch = {"observation.state": torch.from_numpy(observation.state).float()[None], "task": observation.task}
        for name, image in observation.images.items():
            frame = torch.from_numpy(image).to(self.device, non_blocking=True)
            batch[f"observation.images.{name}"] = frame.permute(2, 0, 1)[None].float().div_(255.0)
        return self.preprocess(batch)

    def run_model(self, batch: dict):
        """Predict one action chunk, replaying a captured CUDA Graph when enabled.

        ACT runs about 680 small kernels per call and is CPU launch-bound at batch 1, so capturing
        the forward once and replaying it removes most of the launch overhead.
        """
        torch = self.torch
        if self.cuda_graph:
            try:
                return self._replay(batch)
            except RuntimeError as error:  # e.g. a policy that allocates on the CPU mid-forward
                print(f"CUDA Graph capture failed, falling back to eager: {error}")
                self.cuda_graph = False
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
            return self.policy.predict_action_chunk(batch)

    def _replay(self, batch: dict):
        torch = self.torch
        tensors = {key: value for key, value in batch.items() if isinstance(value, torch.Tensor)}
        if self._graph is None:
            self._static = {key: value.clone() for key, value in tensors.items()}
            static_batch = {**batch, **self._static}
            autocast = {"device_type": "cuda", "dtype": torch.bfloat16, "enabled": self.bf16}
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), torch.inference_mode(), torch.autocast(**autocast):
                for _ in range(3):
                    self.policy.predict_action_chunk(static_batch)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph), torch.inference_mode(), torch.autocast(**autocast):
                self._static_out = self.policy.predict_action_chunk(static_batch)
            self._graph = graph
        for key, value in tensors.items():
            self._static[key].copy_(value, non_blocking=True)
        self._graph.replay()
        return self._static_out.clone()

    def predict_chunk(self, observation: Observation) -> np.ndarray:
        chunk = self.postprocess(self.run_model(self.to_batch(observation)))
        return chunk[0].float().cpu().numpy()


def load_policy(
    kind: str, path: str | None = None, device: str = "cuda", cuda_graph: bool = False, bf16: bool = False
) -> ChunkPolicy:
    if kind == "hold":
        return HoldPolicy()
    if kind == "lerobot":
        return LeRobotPolicy(path, device=device, cuda_graph=cuda_graph, bf16=bf16)
    if kind == "study":
        from vla.study.policy import StudyPolicy

        return StudyPolicy.from_checkpoint(path, device=device)
    raise ValueError(f"Unknown policy kind: {kind}")
