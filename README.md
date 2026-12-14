# cellpose-CTC-baseline

Training and running [cellpose](https://github.com/MouseLand/cellpose) v4 (cellpose-SAM)
on Cell Tracking Challenge data, read either from folders of TIFFs or from OME-Zarrs
(local or remote, e.g. on S3).

How the pieces fit together, from the data sources to cellpose, is described in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Setup

```bash
pixi install            # Python, PyTorch with CUDA, cellpose from GitHub, ngff-zarr, ...
pixi run -e test test   # the unit tests
```

Run the examples below with `pixi run python <script>.py`, from this folder (so that
`cellpose_data.py` is importable).

The pixi environments:

| environment | contents | for |
|---|---|---|
| `default` | everything, cellpose and PyTorch with CUDA (needs an NVIDIA driver for CUDA 13.2+) | training and segmentation |
| `data` | Python, NumPy, tifffile, ngff-zarr, scikit-image, OpenCV; no cellpose, no PyTorch, no GPU | loading and preparing data only: `tiff_items()`, `zarr_items()`, `xy_planes()`, `ortho_planes()`, `materialize()` |
| `test`, `data-test` | the two above, plus pytest | `pixi run -e test test`; in `data-test` the model and GPU tests are skipped |

In the `data` environment, `train()`, `segment()` and the model loaders raise an
`ImportError` saying that cellpose is not installed. Use it, for example, as
`pixi run -e data python prepare.py`, or `pixi install -e data` alone on a machine
without a GPU.

## Example: 2D data (DIC-C2DH-HeLa)

The image is a series of 2D images (`tyx`), and the masks are its labels image `ST`.
5% of the annotated images, but at least two, are held out as the test set.

```python
import logging

import numpy as np

from cellpose_data import load_builtin_model, segment, train, zarr_items

logging.basicConfig(level=logging.INFO)  # see what is being done

url = ("https://s3.cl2.du.cesnet.cz/35b9fef6_a5c7_4724_b7ad_0db97899a356:public"
       "/ctc/OME-Zarrs/DIC-C2DH-HeLa-train.zarr/sample_01")
items = zarr_items(url, "ST")  # one item per annotated 2D image; nothing is downloaded yet

# hold out 5% of the images, but at least two, for testing
rng = np.random.default_rng(0)
order = rng.permutation(len(items))
n_test = max(2, round(0.05 * len(items)))
test_items = [items[i] for i in sorted(order[:n_test])]
train_items = [items[i] for i in sorted(order[n_test:])]

model = load_builtin_model("cpsam_v2", gpu=0)  # start from the official cellpose-SAM weights
model_file, train_losses, test_losses = train(
    model, train_items, test_items,
    gpu=0, n_epochs=100, save_path="models", model_name="HeLa_ST",
)
print("model saved to", model_file)

# segment one of the test images with the trained model
image, truth = test_items[0].load()
masks = segment(model, image, gpu=0)
print(f"{test_items[0].source}: {masks.max()} cells found, {len(np.unique(truth)) - 1} annotated")
```

## Example: 3D data (Fluo-N3DH-CHO)

The image is a series of 3D images (`tzyx`). cellpose trains on 2D images only, so each
volume is cut into 2D planes the way cellpose's GUI tool `make_train.py` does it (see
`ortho_planes()`): YX planes, and ZY and ZX planes stretched along Z by the anisotropy
(Z voxel size / XY pixel size, read here from the OME-Zarr metadata). A cell cut by a
plane can fall apart into pieces; each piece gets its own label (`split_disconnected()`),
since cellpose computes one flow field per label. `make_train.py` means to do the same,
but in its current code the relabelled masks never get saved. The test volumes
are held out *before* the cutting, so no plane of a test volume is trained on.

```python
import logging

import numpy as np
from ngff_zarr import from_ngff_zarr

from cellpose_data import load_builtin_model, ortho_planes, segment, train, zarr_items

logging.basicConfig(level=logging.INFO)  # see what is being done

url = ("https://s3.cl2.du.cesnet.cz/35b9fef6_a5c7_4724_b7ad_0db97899a356:public"
       "/ctc/OME-Zarrs/Fluo-N3DH-CHO-train.zarr/sample_02")
items = zarr_items(url, "ST")  # one item per annotated 3D image

scale = from_ngff_zarr(url).images[0].scale  # voxel size, e.g. {'t': 9.5, 'z': 1.0, 'y': 0.202, 'x': 0.202}
anisotropy = scale["z"] / scale["y"]

# hold out 5% of the volumes, but at least two, for testing
rng = np.random.default_rng(0)
order = rng.permutation(len(items))
n_test = max(2, round(0.05 * len(items)))
test_volumes = [items[i] for i in sorted(order[:n_test])]
train_volumes = [items[i] for i in sorted(order[n_test:])]

train_items = ortho_planes(train_volumes, anisotropy=anisotropy)
test_items = ortho_planes(test_volumes, anisotropy=anisotropy)

model = load_builtin_model("cpsam_v2", gpu=0)
model_file, train_losses, test_losses = train(
    model, train_items, test_items,
    gpu=0, n_epochs=100, save_path="models", model_name="CHO_ST",
    min_train_masks=1,  # planes of a few cells are common here; cellpose's default (5) drops most
)
print("model saved to", model_file)

# segment a whole test volume in 3D with the trained model
volume, truth = test_volumes[0].load()
masks = segment(model, volume, gpu=0, anisotropy=anisotropy)
print(f"{test_volumes[0].source}: {masks.max()} cells found, {len(np.unique(truth)) - 1} annotated")
```

`xy_planes()` is the simpler alternative to `ortho_planes()`: every annotated XY plane of
every volume, nothing resampled or cropped.

> **Note:** `xy_planes()` may be the better choice for the Cell Tracking Challenge GT
> (gold truth) data. Most of its 3D datasets are annotated in only a few XY planes, so full
> or reasonable ZY and ZX planes are practically impossible to get from them: there, a
> ZY/ZX plane would show the annotated cells only as thin stripes in the few annotated rows,
> and everything else, unannotated cells included, as background. `xy_planes()` keeps just
> the annotated XY planes and skips the rest.

## Example: 3D data cut into XY planes only (Fluo-N3DH-CHO)

The same dataset as above, but each volume is cut with `xy_planes()`: one 2D item per
annotated XY plane, in full size, nothing resampled or cropped. The anisotropy is then
needed only for segmenting in 3D. Again, the test volumes are held out before the cutting.

```python
import logging

import numpy as np
from ngff_zarr import from_ngff_zarr

from cellpose_data import load_builtin_model, segment, train, xy_planes, zarr_items

logging.basicConfig(level=logging.INFO)  # see what is being done

url = ("https://s3.cl2.du.cesnet.cz/35b9fef6_a5c7_4724_b7ad_0db97899a356:public"
       "/ctc/OME-Zarrs/Fluo-N3DH-CHO-train.zarr/sample_02")
items = zarr_items(url, "ST")  # one item per annotated 3D image

# hold out 5% of the volumes, but at least two, for testing
rng = np.random.default_rng(0)
order = rng.permutation(len(items))
n_test = max(2, round(0.05 * len(items)))
test_volumes = [items[i] for i in sorted(order[:n_test])]
train_volumes = [items[i] for i in sorted(order[n_test:])]

train_items = xy_planes(train_volumes)  # unannotated planes are skipped
test_items = xy_planes(test_volumes)

model = load_builtin_model("cpsam_v2", gpu=0)
model_file, train_losses, test_losses = train(
    model, train_items, test_items,
    gpu=0, n_epochs=100, save_path="models", model_name="CHO_ST_xy",
)
print("model saved to", model_file)

# segment a whole test volume in 3D with the trained model
scale = from_ngff_zarr(url).images[0].scale  # voxel size, e.g. {'t': 9.5, 'z': 1.0, 'y': 0.202, 'x': 0.202}
anisotropy = scale["z"] / scale["y"]
volume, truth = test_volumes[0].load()
masks = segment(model, volume, gpu=0, anisotropy=anisotropy)
print(f"{test_volumes[0].source}: {masks.max()} cells found, {len(np.unique(truth)) - 1} annotated")
```

## Example: one training dataset from several sources

Training items are plain Python lists of `TrainItem`s, whatever source they come from, so
a training dataset can be put together from any number of sources just by concatenating
the lists. This makes it easy to combine several Cell Tracking Challenge silver truth (ST)
datasets, local or remote, 2D or 3D, OME-Zarr or TIFF, with your own annotated data
into one training dataset. Each image is normalized by cellpose on its own, so the
sources may differ in dtype and intensity range.

Here, the test images are held out from each source separately, so every source is
represented in the test set. 3D sources are held out as whole volumes and only then cut
into 2D planes.

```python
import logging

import numpy as np

from cellpose_data import load_builtin_model, tiff_items, train, xy_planes, zarr_items

logging.basicConfig(level=logging.INFO)  # see what is being done

ctc = "https://s3.cl2.du.cesnet.cz/35b9fef6_a5c7_4724_b7ad_0db97899a356:public/ctc/OME-Zarrs"
rng = np.random.default_rng(0)


def split(items, fraction=0.05, minimum=2):
    """Hold out `fraction` of the items, but at least `minimum`, for testing."""
    order = rng.permutation(len(items))
    n_test = max(minimum, round(fraction * len(items)))
    return [items[i] for i in sorted(order[n_test:])], [items[i] for i in sorted(order[:n_test])]


train_items, test_items = [], []

# several silver truth datasets, 2D ...
for sample in ["DIC-C2DH-HeLa-train.zarr/sample_01",
               "DIC-C2DH-HeLa-train.zarr/sample_02",
               "Fluo-N2DH-GOWT1-train.zarr/sample_01"]:
    train_part, test_part = split(zarr_items(f"{ctc}/{sample}", "ST"))
    train_items += train_part
    test_items += test_part

# ... and 3D: hold out whole volumes, then cut them into 2D planes
train_part, test_part = split(zarr_items(f"{ctc}/Fluo-N3DH-CHO-train.zarr/sample_01", "ST"))
train_items += xy_planes(train_part)
test_items += xy_planes(test_part)

# and your own data: a folder of raw TIFFs and a folder of mask TIFFs
train_part, test_part = split(tiff_items("/path/to/my/raw", "/path/to/my/masks"))
train_items += train_part
test_items += test_part

model = load_builtin_model("cpsam_v2", gpu=0)
model_file, train_losses, test_losses = train(
    model, train_items, test_items,
    gpu=0, n_epochs=100, save_path="models", model_name="combined_ST",
)
print("model saved to", model_file)
```

Every item remembers where it came from (`item.source`), and errors in the data name it.

## What `cellpose_data.py` offers

- **Training items**, loaded lazily, from either source:
  - `tiff_items(raw_dir, masks_dir)`: a folder of raw TIFFs and a folder of mask TIFFs,
    paired by the last number in the file names (e.g. `t013.tif` and `man_seg013.tif`);
  - `zarr_items(url, labels_name, storage_options=None)`: an OME-Zarr image of shape
    `(N, Y, X)` or `(N, Z, Y, X)` (the first axis just indexes the images) and one of its
    labels images.

  Each image is 2D or 3D, in its own dtype and value range; cellpose normalizes it.
- **3D → 2D:** `xy_planes(items)` and `ortho_planes(items, anisotropy, ...)`.
- **Models:** `load_builtin_model(name)` (see `builtin_model_names()`) and `load_model(path)`.
- **Training and segmentation:** `train(model, train_items, test_items, gpu=..., **train_seg_kwargs)`
  and `segment(model, image, gpu=..., **eval_kwargs)`. `gpu` is the zero-based CUDA card
  index (`None` keeps the model where it is).

Problems in the data raise a `DataError` that names the offending image, problems with
models a `ModelError`.

For the overall flow, the volume cache, the helper functions and the reasons behind them,
see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
