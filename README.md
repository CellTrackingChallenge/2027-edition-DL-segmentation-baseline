# cellpose-CTC-baseline

This is [Cellpose-SAM (v4.2)](https://github.com/MouseLand/cellpose) DL-segmenation baseline for the
["ISBI 2027 Cell Tracking Challenge synthetic data challenge"](https://biomedicalimaging.org/2027/challenges/).

One can find here the codebase for reading and training on a dataset that consists of
2D and 3D image pairs (raw + instance segmentation masks) of varying sizes. The dataset
is submitted to the CellPose API itself for network training.

The Cell Tracking Challenge organizers will use this code for their own evaluation.

Claude Opus 5.5 wrote most of the code, and [@xulman](https://github.com/xulman) reviewed it.

Please leave an [issue](https://github.com/CellTrackingChallenge/2027-edition-DL-segmentation-baseline/issues)
whenever you find anything odd 🙊🎯💉💖❕

### Outline

- Installation, [and verification that it runs well](deployment-test/README.md)
- The **central code snippet follows below**.
- An overview of how the pieces fit together, from the data sources to Cellpose, is described in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
- More examples of loading local/remote (OME-Zarr via S3) data are described in [docs/API_USAGE_EXAMPLES.md](docs/API_USAGE_EXAMPLES.md).

## Installation

This is a [pixi](https://pixi.prefix.dev/latest/) project. You can [grab pixi from this webpage](https://pixi.prefix.dev/latest/#installation)
and follow the super simple installation procedure for your platform.

Afterward, you clone this repository and install the pixi environment:

```bash
git clone https://github.com/CellTrackingChallenge/2027-edition-DL-segmentation-baseline.git
cd 2027-edition-DL-segmentation-baseline
pixi install -e gpu13 --frozen
```

This could take a little while because all required libraries, including
PyTorch and CUDA, need to be downloaded. The `--frozen` parameter should
attempt to use the [versions pinned in this project](pixi.lock).

To be on the safe side, [we provide a small verification suite](deployment-test/README.md).

The following command would enter the compute environment:

```bash
pixi shell -e gpu13
```

However, [more environments](deployment-test/README.md#2-choose-and-install-one-environment) are available
in this project — also try `pixi info`.


## The central code snippet

The following piece of code will make Cellpose train and produce a model for
your prepared data.

Just start the Python environment:

```bash
pixi s -e gpu13 --frozen
python

# or
pixi run -e gpu13 --frozen python
```

And then use the following code:

```python
import logging
logging.basicConfig(level=logging.INFO)
# NB: only a little more verbose logging

import numpy as np
import cellpose_data as CD

# scans both folders to discover all available image (raw+mask) pairs
imgs = CD.tiff_items('raw', 'masks', 'metadata.csv')

# the training data `imgs` can be appended, e.g.:
imgs += CD.tiff_items('raw_fromAnotherGenerator', 'masks_fromAnotherGenerator', 'metadata_fromAnotherGenerator.csv')
imgs += CD.zarr_items('http://remote.cz/data.ome.zarr/BF-C2DL-HSC_01', 'masks')
imgs += CD.zarr_items('local/dir/data.ome.zarr/Fluo-N2DL-HeLa_02', 'masks')

# each 3D image in `imgs` convert into (and replace with) a series of 2D images
# by taking ~10 slices from each XY, XZ, YZ plane
imgs_2D = CD.ortho_planes(imgs)
# NB example output for CTC ST data:
# INFO:cellpose_data:8515 item(s) -> 30007 2D item(s): 773 volume(s) sliced into 6805 YX, 7730 ZY, 7730 ZX planes (anisotropy 3.96825, 4.83092, 4.9505, 7.93651, 11.1111)
#
# 👉 HERE ^^^^^^^, the LIMITS applies: <30k file count and <12 Gpx in total (for raw images)

# prepare for training data split
rng = np.random.default_rng(0)
order = rng.permutation(len(imgs_2D))

# and split into 15% test and 85% train, but not less than 5
n_test = max(5, round(0.15 * len(imgs_2D)))
test_2Ds = [ imgs_2D[i] for i in sorted(order[:n_test])]
train_2Ds = [ imgs_2D[i] for i in sorted(order[n_test:])]

# example uses zero-based GPU #2 -- see nvidia-smi listing
model = CD.load_builtin_model(gpu=2)
train_res = CD.train(model, train_2Ds, test_2Ds, model_name="my_model_variant42")
```

