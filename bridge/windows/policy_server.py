"""Serve a policy on the Windows GPU. The Mac sends observations and executes the returned chunks.

python -m bridge.windows.policy_server --policy lerobot --path outputs/train/act_pick_place/checkpoints/last/pretrained_model
python -m bridge.windows.policy_server --policy study --path outputs/study/caip_pooled/best.pt
python -m bridge.windows.policy_server --policy hold   # latency test, arm holds still
python -m bridge.windows.policy_server --policy lerobot --path ... --cuda-graph --bf16   # see bench/README.md
"""

from __future__ import annotations

import argparse
import time
import traceback

import zmq

from bridge.policy_protocol import ActionChunk, Observation, error_frames
from vla.policies import ChunkPolicy, load_policy

BIND_ADDRESS = "tcp://0.0.0.0:5556"


def handle(policy: ChunkPolicy, frames: list[bytes]) -> list[bytes]:
    """Answer one request. Any failure becomes an error reply, so the REP socket always replies."""
    seq = 0
    try:
        observation = Observation.from_frames(frames)
        seq = observation.seq
        start = time.perf_counter()
        actions = policy.predict_chunk(observation)
        server_ms = (time.perf_counter() - start) * 1000.0
        return ActionChunk(actions=actions, seq=seq, server_ms=server_ms).to_frames()
    except Exception as error:  # a bad request or a policy bug must not take the server down
        traceback.print_exc()
        return error_frames(error, seq)


def serve(policy: ChunkPolicy, socket: zmq.Socket, max_requests: int | None = None) -> None:
    """Reply to every request, including failed ones.

    Before this, an exception (an unknown camera name, a malformed request, a CUDA error) ended
    the server, and the Mac client could only see repeated 2 s timeouts.
    """
    handled = 0
    while max_requests is None or handled < max_requests:
        socket.send_multipart(handle(policy, socket.recv_multipart()))
        handled += 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve action chunks to the Mac over ZeroMQ.")
    parser.add_argument("--policy", choices=["hold", "lerobot", "study"], required=True)
    parser.add_argument("--path", help="Checkpoint directory (lerobot) or .pt file (study)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bind", default=BIND_ADDRESS)
    parser.add_argument("--cuda-graph", action="store_true", help="Capture the forward once and replay it (lerobot)")
    parser.add_argument("--bf16", action="store_true", help="bf16 autocast (lerobot)")
    args = parser.parse_args()

    policy = load_policy(args.policy, args.path, device=args.device, cuda_graph=args.cuda_graph, bf16=args.bf16)
    context = zmq.Context.instance()
    socket = context.socket(zmq.REP)
    socket.bind(args.bind)
    print(f"Serving {args.policy} policy on {args.bind}")
    try:
        serve(policy, socket)
    finally:
        socket.close()
        context.term()


if __name__ == "__main__":
    main()
