"""LeRobotPolicy's own logic (batching, eager fallback), tested on the CPU without a checkpoint."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bridge.policy_protocol import Observation  # noqa: E402
from vla.policies import HoldPolicy, LeRobotPolicy, load_policy  # noqa: E402


class FakeLeRobotModel:
    """Returns a [1, horizon, 6] chunk whose values encode the mean of the state, like a tiny policy."""

    def __init__(self, horizon: int = 4):
        self.horizon = horizon
        self.calls = 0

    def predict_action_chunk(self, batch):
        self.calls += 1
        return batch["observation.state"].mean().expand(1, self.horizon, 6).clone()


def make_policy(cuda_graph: bool = False) -> LeRobotPolicy:
    """Build a LeRobotPolicy around fakes, skipping the checkpoint loading in __init__."""
    policy = LeRobotPolicy.__new__(LeRobotPolicy)
    policy.policy = FakeLeRobotModel()
    policy.preprocess = lambda batch: batch
    policy.postprocess = lambda chunk: chunk
    policy.device = "cpu"
    policy.torch = torch
    policy.bf16 = False
    policy.cuda_graph = cuda_graph
    policy._graph = None
    return policy


def observation() -> Observation:
    image = np.full((4, 6, 3), 255, dtype=np.uint8)
    image[0, 0] = (0, 51, 102)
    return Observation(state=np.arange(6, dtype=np.float32), images={"wrist": image}, task="pick")


def test_to_batch_converts_hwc_uint8_frames_to_chw_floats():
    batch = make_policy().to_batch(observation())

    frame = batch["observation.images.wrist"]
    assert frame.shape == (1, 3, 4, 6) and frame.dtype == torch.float32
    torch.testing.assert_close(frame[0, :, 0, 0], torch.tensor([0.0, 0.2, 0.4]))
    assert float(frame[0, :, 1:, :].min()) == 1.0
    assert batch["observation.state"].shape == (1, 6)
    assert batch["task"] == "pick"


def test_predict_chunk_returns_a_float_horizon_by_joints_array():
    chunk = make_policy().predict_chunk(observation())

    assert chunk.shape == (4, 6) and chunk.dtype == np.float32
    np.testing.assert_allclose(chunk, 2.5)  # mean of arange(6)


def test_cuda_graph_failure_falls_back_to_eager_once():
    policy = make_policy(cuda_graph=True)
    replays = []

    def failing_replay(batch):
        replays.append(batch)
        raise RuntimeError("operation not permitted when stream is capturing")

    policy._replay = failing_replay

    first = policy.predict_chunk(observation())
    second = policy.predict_chunk(observation())

    assert len(replays) == 1  # graph mode is switched off after the first failure
    assert policy.cuda_graph is False
    assert policy.policy.calls == 2
    np.testing.assert_array_equal(first, second)


def test_hold_policy_repeats_the_current_state():
    chunk = HoldPolicy(horizon=3).predict_chunk(observation())
    assert chunk.shape == (3, 6) and chunk.dtype == np.float32
    np.testing.assert_array_equal(chunk, np.tile(np.arange(6, dtype=np.float32), (3, 1)))


def test_load_policy_rejects_unknown_kinds():
    assert isinstance(load_policy("hold"), HoldPolicy)
    with pytest.raises(ValueError, match="Unknown policy kind: diffusion"):
        load_policy("diffusion")
