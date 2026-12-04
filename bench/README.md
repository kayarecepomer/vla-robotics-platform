# Policy inference benchmarks

How fast can the Windows GPU node turn an observation into an action chunk, and where does the time go?
All numbers were measured on one **RTX 5070 (12 GB)** with PyTorch 2.11 + CUDA 12.8 on Windows 11, using the SO-101
observation shape (6-D joint state, two 640x480 cameras) and ACT with LeRobot's default architecture (ResNet-18 backbone,
chunk size 100). Latency is per action chunk, timed with CUDA events after warm-up. Raw JSON lives in `results/`.

## 1. ACT forward pass

```bash
python -m bench.policy_latency --policy act --batch-sizes 1,4,8 --iters 500
```

| Variant (batch 1) | mean ms | p99 ms | chunks/s |
|---|---:|---:|---:|
| fp32 eager (what the server ran before) | 14.0 | 17.2 | 71 |
| TF32 tensor cores | 9.5 | 14.2 | 105 |
| bf16 autocast | 12.4 | 19.6 | 81 |
| bf16 + CUDA Graph | 4.4 | 5.1 | 225 |
| **bf16 + CUDA Graph + channels-last (NHWC)** | **4.0** | **4.6** | **251** |

**Why CUDA Graphs win:** `python -m bench.profile_act` shows one ACT call launches **~680 kernels**, and the GPU is busy
for only **~40%** of the wall time (6.3 ms of kernels in 15.8 ms). At batch 1 the model is CPU launch-bound, so bf16 alone
barely helps (autocast adds its own cast kernels). Capturing the whole forward once and replaying it removes the per-kernel
launch cost: **3.5x lower latency and 3.7x lower p99 jitter**. Channels-last removes cuDNN's NCHW-to-NHWC transpose kernels
(~8% of GPU time in the profile).

Batching (several arms or simulated envs per request) amortizes launches differently:

| chunks/s | batch 1 | batch 4 | batch 8 |
|---|---:|---:|---:|
| fp32 eager | 71 | 107 | 132 |
| bf16 + CUDA Graph + NHWC | 251 | 277 | 263 |

Once launch overhead is gone the GPU saturates around batch 4. Beyond that, bigger batches only add latency.

**Upstream bug found along the way:** ACT allocates its zero latent on the CPU and calls `.to(device)` on every forward,
a blocking host-to-device copy that makes CUDA Graph capture fail outright. The CUDA Graph rows above use a one-line fix
(allocate on the weight's device). Upstream LeRobot's own comment already marks this as a TODO.

## 2. End-to-end policy server

```bash
python -m bench.server_roundtrip --cpu-preprocess                 # original server path
python -m bench.server_roundtrip                                  # uint8 upload + GPU preprocessing
python -m bench.server_roundtrip --cuda-graph --dtype bf16        # + CUDA Graph
```

The real wire protocol (`bridge/policy_protocol.py`, ZeroMQ REQ/REP, two JPEG frames of about 65 KB total) and the real
`vla.policies.LeRobotPolicy` code path, over localhost. Mean ms per request, averaged over two interleaved runs of 300:

| Stage | original | + GPU preprocessing | + CUDA Graph (bf16) |
|---|---:|---:|---:|
| client JPEG encode | 5.2 | 2.7 | 2.8 |
| transport | 0.5 | 0.3 | 0.3 |
| server JPEG decode | 5.6 | 2.8 | 2.9 |
| preprocess (to float, normalize) | 4.1 | 0.6 | 0.6 |
| forward | 21.1 | 10.8 | 4.5 |
| postprocess | 0.2 | 0.2 | 0.2 |
| **end to end (mean / p99)** | **36.7 / 48.9** | **17.3 / 25.2** | **11.2 / 14.9** |

The original server converted frames to float32 on the CPU (4x the bytes, and a full CPU pass) before uploading them.
Uploading uint8 frames and converting on the GPU removes most of that stage.

**Caveat:** client and server run as two threads in one Python process here, so CPU work on one side (the GIL, float
conversion) also slows the other. That is why the client's JPEG encode and the eager forward look faster once the server
stops hogging the CPU. On the real setup the client runs on the Mac, so expect a smaller gain there than the 3.3x shown
here. The CUDA Graph gain in the forward-only table above is measured in isolation and does not have this effect.

With raw (uncompressed) frames the round trip drops to about 6.8 ms on localhost but sends 1.8 MB per request, so JPEG stays the
default for the Wi-Fi/LAN link to the Mac.

Turn it on in the server:

```bash
python -m bridge.windows.policy_server --policy lerobot --path <checkpoint> --cuda-graph --bf16
```

## 3. SmolVLA (not optimized yet)

`lerobot/smolvla_base`, three 512x512 cameras, 10 flow-matching steps: **234 ms** per chunk in fp32 eager, with bf16
autocast no faster (252 ms). At 50 actions per chunk that is still about 213 actions/s, faster than the arm's 30 Hz control
loop, but too slow to replan often. Next steps: profile it the same way, cache the VLM prefix across replans, and try
fewer denoising steps (checking the accuracy cost on the real arm).

## Reproduce

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install "lerobot[smolvla]" -e ".[dev]" opencv-python
python -m bench.policy_latency --policy act
python -m bench.profile_act
python -m bench.server_roundtrip --cuda-graph --dtype bf16
```

`torch.compile` needs Triton, which has no official Windows build, so it is reported as unavailable on this machine.
