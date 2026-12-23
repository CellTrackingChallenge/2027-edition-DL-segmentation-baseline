# Deployment

## 1. Get a recent pixi (0.87.0)

The GPU environments rely on pixi's CUDA-aware platforms, so use pixi **0.87.0** (or
newer) -- at this version, the project setup ([`pixi.toml`](../pixi.toml)) was created.
An already installed pixi upgrades itself:

```bash
pixi --version                      # check what you have
pixi self-update                    # upgrade to the latest release

# ❗ PREFERRED:
pixi self-update --version 0.87.0   # pin to exactly this version
```

## 2. Choose and install one environment

There are two GPU environments; pick **one** that matches the hosting machine:

| environment | CUDA | NVIDIA driver supports at least | GPU generation |
|-------------|------|---------------------------------|----------------|
| `gpu12`     | 12   | CUDA 12.6                       | Pascal (sm_6x) and newer |
| `gpu13`     | 13   | CUDA 13.2                       | Ampere (sm_8x) and newer |

`nvidia-smi` shows the highest CUDA version the installed driver supports (top right corner).

👉 Install and enter the chosen environment, e.g.:

```bash
❗
pixi s -e gpu13 --frozen
```

`--frozen` installs exactly the versions pinned in [`pixi.lock`](../pixi.lock), without re-solving, so every deployment gets identical packages (theoretically...).

## 3. Test the deployment

From **in**side the environment:

```bash
python deployment-test/test_cuda_cellpose.py
```

Or, from **out**side of the environment:

```bash
pixi run -e gpu13 --frozen python deployment-test/test_cuda_cellpose.py
```

The script checks that PyTorch sees CUDA, that the default Cellpose model sits on a GPU, and
that segmenting Fiji's Blobs image ([`data/blobs.gif`](data/blobs.gif))
reproduces stored reference labels. The first run downloads the Cellpose model weights (~1 GB).

What to look for in the output:

```
CUDA available:  True                               <-- must be True
...
Cellpose model device: cuda:0                       <-- must be cuda:N, not cpu
Segmented objects: 64 (reference 64)
Mismatching samples: 0/651 (0.00%, allowed 2%)      <-- at most 2% may differ
OK: deployment test passed                          <-- the final verdict
```

The script exits with `0` on success and `1` on failure. Small mismatches on other GPU
generations are expected (floating-point differences flip a few object-border pixels);
a large mismatch means the machinery does not work as it should.
