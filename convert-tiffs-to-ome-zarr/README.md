# to_zarr

Converts time-lapse image data and their segmentation masks into a single
**OME-Zarr 0.6** container, packed as a zipped OME-Zarr (**`.ozx`**, RFC-9).
Each dataset sequence becomes one multiscale image, and its masks are stored as
an OME-Zarr label image beneath it.

The environment and tasks are managed with [pixi](https://pixi.sh); the
OME-Zarr writing is done with [ngff-zarr](https://github.com/fideus-labs/ngff-zarr).

## Input

Two folders next to this project, `../raw` and `../masks`, with TIFF files named

```
raw/<prefix>_t<NNNN>.tif        original data
masks/<prefix>_mask<NNNN>.tif   segmentation masks (label images)
```

- `<prefix>` names a dataset sequence, e.g. `BF-C2DL-HSC_01`; it becomes the
  group name in the output.
- `<NNNN>` is the time index. For each prefix it must run 0 … N-1 with no gaps,
  in both folders, and the raw and mask files with the same prefix and index
  form a pair.
- Each file is one time point: a single page (2D) or a multi-page Z stack (3D).
  Within a prefix, all frames and both members of each pair must have the same
  shape.

Calibration comes from **`scales.yaml`** (in this folder), one entry per prefix:

```yaml
'Fluo-N3DH-CHO_01':
  pixel_unit: 'microns'
  pixel_scale: [1, 0.202, 0.202]   # [z,] y, x
  time_unit: 'min'
  time_scale: 9.5                  # frame interval
```

`pixel_scale` lists the spatial axes in array order: `[y, x]` for 2D and
`[z, y, x]` for 3D. Units are translated to the UDUNITS-2 names OME-Zarr
requires (`microns` → `micrometer`, `min` → `minute`, plus a few other common
spellings). Entries for prefixes without data are ignored; a prefix with data
but no entry stops the conversion before anything is written.

## Output layout

```
data.ome.zarr/                         (packed into data.ozx)
  zarr.json                            plain Zarr v3 root group
  <prefix>/                            raw data: multiscale image
    scale0/<prefix>, scale1/<prefix>, …
    labels/                            labels group: "labels": ["masks"]
      masks/                           masks: multiscale label image ("image-label")
        scale0/masks, scale1/masks, …
```

All groups sit flat directly under the root, one per prefix. The array paths
(`scaleN/<name>`) follow ngff-zarr's naming convention.

### Axes and calibration

- Axes: `t, y, x` (2D) or `t, z, y, x` (3D).
- Full resolution: scale from `scales.yaml`, translation 0.

### Pyramid

- Downsampled in **XY only** by a factor of 2 per level; t and z are never
  downsampled.
- **3 levels** (full resolution plus 2), **4 for `BF-C2DL-HSC`**. Odd sizes are
  rounded down (1010 → 505 → 252 → 126).
- Raw data: **binning** (block mean, `DASK_BIN_SHRINK`). Masks: **mode** (the
  most frequent label in each 2×2 block, the smaller label on a tie,
  `DASK_IMAGE_MODE`). Mode never creates new label values. The coarser levels
  are meant for quick visual overview, not exact work.
- Coarser levels carry the translations OME-Zarr 0.6 describes for binning:
  `(level pixel size − full-resolution pixel size) / 2` in physical units.
  Example for Fluo-N3DH-CHO_01 (raw and masks identical):

  | level | scale t, z, y, x       | translation y, x |
  |-------|------------------------|------------------|
  | 0     | 9.5, 1.0, 0.202, 0.202 | 0, 0             |
  | 1     | 9.5, 1.0, 0.404, 0.404 | 0.101, 0.101     |
  | 2     | 9.5, 1.0, 0.808, 0.808 | 0.303, 0.303     |

### Chunks and shards

- Inner chunks: **128 × 128** (2D) and **32 × 32 × 32** (3D), one time point
  deep. An axis shorter than the chunk gets a chunk of its own length, e.g.
  1 × 5 × 32 × 32 for a 5-slice stack.
- Zarr v3 sharding with **one time point per shard**; chunks compressed with
  zstd.
- Each image group has consolidated metadata, written once its `labels`
  are in place, so readers that rely on it also see the labels.

### `.ozx` archive

Written with ngff-zarr's `write_store_to_zip`, following RFC-9: entries stored
without ZIP compression, the root `zarr.json` first, all other `zarr.json` files
before any data, ZIP64, and the ZIP comment
`{"ome": {"version": "0.6", "zipFile": {"centralDirectory": {"jsonFirst": true}}}}`.

## Usage

```bash
pixi install          # set up the environment (uses pixi.lock)
pixi run convert      # ../raw + ../masks  ->  ../data.ome.zarr
pixi run pack         # ../data.ome.zarr   ->  ../data.ozx
pixi run validate     # check ../data.ozx against ../raw and ../masks
```

Extra arguments are passed on to the scripts:

```bash
pixi run convert --only BF-C2DL-HSC_01 DIC-C2DH-HeLa_01   # selected prefixes only
pixi run convert --skip-existing                          # resume an interrupted run
pixi run convert --scales other.yaml                      # different calibration file
pixi run validate --every 10                              # compare every 10th time point
```

To use other paths, call the scripts directly:

```bash
pixi run python convert.py  RAW_DIR MASKS_DIR OUT.ome.zarr [--only …] [--skip-existing] [--scales FILE]
pixi run python pack.py     OUT.ome.zarr OUT.ozx
pixi run python validate.py RAW_DIR MASKS_DIR OUT.ozx|OUT.ome.zarr [--only …] [--every N] [--scales FILE]
```

`--skip-existing` treats a group as finished only once its metadata has been
consolidated, which is the last step of converting a group. The directory store
and the `.ozx` exist side by side after packing, so plan disk space for about
twice the final size; the directory can be deleted once the archive validates.

## Validation

`validate.py` accepts either the `.ozx` or the directory store and checks:

- **archive layout** (`.ozx` only): root `zarr.json` first, JSON before data,
  no ZIP compression, OME version in the ZIP comment;
- **metadata**: every image group, its `labels` group and label image, through
  ngff-zarr's OME-Zarr 0.6 validator; that `labels` lists `masks`; that the
  label image has `image-label`; that consolidated metadata is present;
- **pyramids** of both raw and masks: number of levels, shapes, scale,
  translation and axis units (from `scales.yaml`), inner chunks, one time point
  per shard;
- **data**: the full-resolution level reproduces every raw and mask TIFF exactly
  (or every N-th with `--every N`).

It prints `OK` or `FAILED` with reasons per prefix and exits non-zero on any
failure.

## Files

| file          | purpose                                          |
|---------------|--------------------------------------------------|
| `convert.py`  | TIFF pairs → OME-Zarr 0.6 directory store         |
| `pack.py`     | directory store → RFC-9 `.ozx`                    |
| `validate.py` | checks the result against the source TIFFs        |
| `scales.yaml` | per-prefix pixel size, frame interval and units   |
| `pixi.toml`   | environment and the `convert` / `pack` / `validate` tasks |

## Notes

- Python is limited to `< 3.14` because `numcodecs` had no binary wheels for
  newer versions; `zarr` and `numcodecs` come from conda-forge for the same
  reason.
- `ngff-zarr` is installed from PyPI with the `remote` (S3 / remote storage via
  obstore) and `validate` (jsonschema) extras, and pinned to `>=0.54, <0.55`:
  `convert.py` uses its internal `ngff_zarr._zarrista_utils.consolidate_metadata`,
  which may move in later versions.
- ngff-zarr has no writer for label images, so `convert.py` writes the masks as
  a multiscale image under `labels/masks`, then adds the `labels` group and the
  `image-label` key itself.
- Scales and translations can carry floating-point noise in the JSON
  (e.g. `0.30300000000000005`); the validator compares them with a tolerance.
