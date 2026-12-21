"""Deployment test: CUDA availability + Cellpose on GPU + reproducible segmentation.

Segments Fiji's "Blobs" sample (data/blobs.gif, from https://imagej.net/images/blobs.gif)
with the default Cellpose model and compares every 100th pixel of the resulting label
image against reference values recorded on a known-good deployment.

Labels are integers, so a numeric delta is meaningless (label 13 vs 14 are different
objects). Instead, a small fraction of sampled pixels is allowed to differ, to absorb
floating-point differences that flip a few border pixels between objects/background.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

IMAGE_PATH = Path(__file__).parent / "data" / "blobs.gif"
SAMPLE_STEP = 100
MAX_MISMATCH_FRACTION = 0.02  # up to 2% of sampled pixels may differ

# masks.ravel()[::100] of Cellpose v4.2.1.1 (cpsam) on blobs.gif, raw palette indices,
# recorded on NVIDIA A100 with pixi env gpu13; 64 objects found
REFERENCE_SAMPLES = np.array([
    0, 3, 0, 0, 4, 5, 0, 0, 1, 0, 0, 0, 0, 1, 3, 0, 2, 4, 0, 3, 0, 0, 4, 5, 3, 6, 0, 0,
    5, 0, 0, 1, 0, 0, 0, 0, 1, 3, 0, 0, 4, 0, 3, 6, 7, 4, 5, 0, 6, 0, 8, 0, 0, 11, 1, 0,
    9, 0, 11, 1, 3, 9, 0, 0, 10, 3, 6, 7, 0, 5, 0, 0, 0, 0, 0, 12, 11, 1, 0, 9, 12, 11,
    0, 0, 0, 7, 0, 0, 0, 0, 7, 0, 0, 12, 11, 0, 0, 0, 12, 11, 0, 0, 9, 12, 0, 13, 0, 0,
    0, 0, 0, 0, 0, 17, 15, 14, 12, 11, 17, 0, 14, 12, 0, 13, 0, 0, 0, 0, 0, 0, 16, 0,
    15, 0, 0, 0, 17, 15, 14, 12, 0, 17, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0, 18, 16, 17, 15,
    0, 0, 0, 17, 15, 0, 0, 0, 17, 0, 19, 0, 0, 0, 18, 0, 0, 0, 20, 18, 16, 17, 0, 20, 0,
    0, 17, 0, 0, 22, 21, 0, 0, 19, 22, 0, 0, 18, 0, 0, 23, 20, 18, 0, 24, 23, 0, 22, 0,
    0, 23, 0, 22, 21, 25, 0, 0, 22, 0, 0, 18, 0, 24, 23, 0, 0, 0, 24, 23, 26, 22, 27,
    25, 23, 26, 22, 27, 25, 0, 0, 0, 0, 0, 0, 0, 24, 0, 0, 0, 27, 0, 23, 26, 22, 27, 25,
    0, 26, 0, 27, 25, 29, 0, 0, 0, 0, 0, 27, 0, 0, 0, 0, 27, 0, 0, 26, 0, 27, 25, 29, 0,
    0, 0, 28, 29, 0, 30, 0, 0, 0, 27, 30, 31, 0, 0, 0, 0, 29, 34, 32, 33, 0, 29, 0, 30,
    0, 0, 0, 0, 30, 31, 34, 0, 0, 30, 31, 34, 32, 33, 0, 0, 34, 32, 33, 0, 0, 0, 30, 0,
    0, 0, 0, 30, 31, 34, 0, 36, 0, 38, 34, 32, 36, 37, 0, 0, 0, 0, 0, 0, 0, 30, 0, 0, 0,
    0, 0, 38, 34, 41, 36, 37, 38, 34, 41, 36, 37, 0, 0, 0, 0, 40, 39, 0, 0, 0, 0, 0, 0,
    0, 38, 0, 41, 36, 37, 0, 0, 0, 0, 0, 39, 0, 0, 43, 40, 39, 42, 0, 43, 0, 0, 0, 44,
    0, 0, 41, 0, 0, 0, 0, 0, 0, 40, 39, 42, 47, 43, 40, 46, 42, 44, 43, 0, 0, 0, 44, 0,
    45, 0, 0, 0, 0, 45, 47, 43, 0, 46, 0, 47, 43, 0, 46, 48, 44, 43, 0, 0, 48, 44, 0,
    45, 0, 0, 0, 0, 0, 47, 0, 0, 46, 48, 0, 0, 49, 46, 48, 44, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 47, 0, 49, 46, 48, 0, 50, 49, 0, 48, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 50, 49, 0, 48, 0, 50, 0, 0, 0, 0, 0, 52, 0, 0, 0, 54, 52, 0, 50, 0, 0, 0, 0,
    50, 0, 0, 0, 53, 50, 0, 55, 0, 0, 54, 52, 55, 0, 51, 54, 0, 0, 0, 0, 0, 0, 53, 0, 0,
    55, 0, 53, 54, 0, 55, 0, 56, 54, 0, 0, 0, 0, 54, 58, 53, 0, 57, 0, 58, 53, 0, 57,
    55, 58, 0, 54, 0, 55, 0, 56, 54, 58, 0, 59, 57, 0, 58, 53, 59, 57, 0, 58, 0, 0, 57,
    55, 58, 56, 0, 0, 60, 0, 0, 0, 58, 60, 59, 57, 0, 58, 0, 0, 57, 0, 58, 0, 0, 0, 0,
    0, 0, 0, 0, 60, 0, 0, 0, 58, 0, 59, 0, 0, 61, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    60, 0, 0, 0, 61, 0, 62, 64,
], dtype=np.uint16)
REFERENCE_NUM_OBJECTS = 64


def check_cuda():
    print(f"PyTorch version: {torch.__version__}")
    cuda_ok = torch.cuda.is_available()
    print(f"CUDA available:  {cuda_ok}")
    if cuda_ok:
        print(f"CUDA version:    {torch.version.cuda}")
        print(f"cuDNN version:   {torch.backends.cudnn.version()}")
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    return cuda_ok


def load_blobs():
    # keep palette mode: indices are the raw values (blobs bright on dark background);
    # .convert() would apply the inverting LUT
    return np.array(Image.open(IMAGE_PATH))


def main():
    ok = check_cuda()

    from cellpose import models

    # default model in Cellpose v4 is "cpsam"
    model = models.CellposeModel(gpu=True)
    device = next(model.net.parameters()).device
    print(f"Cellpose model device: {device}")
    if device.type != "cuda":
        print("FAIL: Cellpose model is NOT on a GPU")
        ok = False

    masks, _, _ = model.eval(load_blobs())
    samples = masks.ravel()[::SAMPLE_STEP]
    num_objects = int(masks.max())
    print(f"Segmented objects: {num_objects} (reference {REFERENCE_NUM_OBJECTS})")

    if samples.shape != REFERENCE_SAMPLES.shape:
        print(f"FAIL: got {samples.size} samples, expected {REFERENCE_SAMPLES.size}")
        return 1

    mismatches = int(np.count_nonzero(samples != REFERENCE_SAMPLES))
    fraction = mismatches / samples.size
    print(f"Mismatching samples: {mismatches}/{samples.size} ({fraction:.2%}, "
          f"allowed {MAX_MISMATCH_FRACTION:.0%})")
    if fraction > MAX_MISMATCH_FRACTION:
        print("FAIL: segmentation differs from reference")
        ok = False

    print("OK: deployment test passed" if ok else "FAIL: deployment test failed")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
