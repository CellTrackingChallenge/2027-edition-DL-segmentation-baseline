# How `cellpose_data.py` works

A bird's-eye view of the module: what happens to the data from its source to cellpose,
which function does what, and why. The boxes along the way point out the helpers and
the less obvious details; skip them for the overview.

## The flow at a glance

```
 sources                     items (lazy)                       NumPy, in memory       cellpose
 ───────                     ────────────                       ────────────────       ────────
 TIFF folders ─ tiff_items() ─┐
                              ├─► [TrainItem, ...]  whole 2D or 3D images
 OME-Zarr ───── zarr_items() ─┤         │
 saved .npz ──── npz_items() ─┘         │
                                        │ 3D only: cut into 2D planes
                                        ▼
                          xy_planes() / ortho_planes()
                                        │
                                        ▼
                              [TrainItem, ...]  2D planes, still lazy
                                        │
                     train() ─► materialize() ─► TrainItem.load() ─► images, masks ─► train_seg()

 load_builtin_model() / load_model() ─► CellposeModel ─► train() / segment()
```

Nothing is read into memory until `train()` needs it, with a few deliberate exceptions
(the masks, to find out what is annotated; see below). Up to that point, everything is
lists of `TrainItem`s.

## 1. Sources → items

A **`TrainItem`** is one annotated image, 2D `(Y, X)` or 3D `(Z, Y, X)`, that is not read
yet. It is a small frozen record:

| field | meaning |
|---|---|
| `source` | human-readable origin, e.g. `…/sample_02 [t=5] + labels/ST`, used in logs and errors |
| `key` | the file-name number (TIFF) or the index along the leading axis (zarr) |
| `load_raw`, `load_mask` | functions without arguments that return the raw image and its mask |
| `anisotropy` | Z voxel size / XY pixel size of a 3D image, used by `ortho_planes()`; `None` if not known or not applicable (2D images, cut planes) |

Items are plain Python objects in plain lists, so lists from different sources can be
concatenated, sliced, shuffled or split into train and test sets freely.

- **`tiff_items(raw_dir, masks_dir, metadata_csv)`**: one item per mask file, paired with
  the raw file that ends with the same number (`t013.tif` ↔ `man_seg013.tif`). Each TIFF
  is one 2D or 3D image. Reads only the folder listings and the CSV, no pixels. TIFFs do
  not carry the voxel size reliably, so it comes from the metadata CSV, read with
  `read_tiff_metadata()` into one `TiffMetadata` per image (file names, size and voxel
  size along X, Y and maybe Z): every paired raw image must have a row naming the same
  mask, and the item gets the row's anisotropy (Z voxel size / Y voxel size; `None` for
  2D). On loading, both files must have the size the row gives.
- **`zarr_items(url, labels_name, storage_options=None)`**: one item per *annotated*
  image of an OME-Zarr image of shape `(N, Y, X)` or `(N, Z, Y, X)` and its labels image
  `labels/<labels_name>`. The leading axis only enumerates the images, whatever it is
  called (`t` in CTC data). For 3D images, every item's `anisotropy` is the voxel size
  along Z divided by the one along Y, from the OME-Zarr metadata (a warning is logged if
  the Y and X voxel sizes differ: unequal XY sampling is not corrected for anywhere).

- **`npz_items(path)`**: one item per image of a file written by **`save_npz(path,
  items, compress=False)`**, which loads the items with `materialize()` (so the size
  statistics are logged) and saves every image and mask, in its own dtype and shape, into
  one NumPy `.npz` file, with each item's `source`, `key` and `anisotropy` (NaN for
  `None`) and a format marker; nothing is pickled. The items keep their key and
  anisotropy, and their source becomes `<path> [<i>] <original source>`. A dataset
  prepared once (sampled, cut into planes, relabelled) can so be reused as it is.
  With `loaded=(images, masks)`, the result of an earlier `materialize(items)`,
  `save_npz()` saves those arrays instead of loading the items again: it checks that the
  counts match and runs `validate()` on every pair, and still takes `source`, `key` and
  `anisotropy` from the items, which is why it takes the items and not the arrays alone.

> [!NOTE]
> **The open `.npz` file.** `npz_items()` items read through one `_NpzFile`, which opens
> the file on first use and keeps it open: `np.load()` reads the whole zip directory, so
> opening the file again for every one of thousands of arrays would be slow.

> [!NOTE]
> **What is read up front.** `zarr_items()` reads the whole labels image once, to find
> out which images contain any label (`(labels != 0).any(...)` over everything but the
> leading axis); images whose labels are all zero are skipped. The raw image is not read.

> [!TIP]
> **Helpers.** `file_number()` takes the last number in a file name; `_numbered_tiffs()`
> lists a folder's TIFFs and refuses two files with the same number; `_read_tiff()` is
> the TIFF loader, checking the shape against the metadata;
> `_open_full_resolution()` opens the first multiscale level of an OME-Zarr through
> `ngff-zarr`, which returns a lazy dask array; `_image_at()` is the zarr loader itself:
> it slices image *i* out of the lazy array, still without reading it.

> [!NOTE]
> **Local or remote.** `url` may be a local path, an `https://` URL or an `s3://` one;
> `storage_options` (e.g. credentials) go to `ngff-zarr`. Nothing about the CTC layout is
> hard-coded: the folders and the labels name are always given explicitly.

## 2. 3D → 2D planes (3D data only)

cellpose trains on 2D images only, so 3D items are turned into 2D plane items first.
Both functions pass 2D items through unchanged, so mixed lists are fine.

- **`xy_planes(items)`**: one item per annotated XY plane. Nothing is resampled.
- **`ortho_planes(items, planes_per_orientation=10, orientations=…, seed=0)`**:
  what cellpose's GUI tool `make_train.py` does: for each volume, randomly chosen
  annotated planes in each orientation, YX, ZY and ZX; ZY and ZX planes are stretched
  along Z by the volume's own `item.anisotropy` (Z voxel size / XY pixel size), so
  volumes of different datasets can be mixed. A 3D item without an anisotropy, or with
  one below 1, is a `DataError`. `seed` makes the choice repeatable.

Each function works in two phases:

1. **Planning**, when it is called: each mask volume is read once (`np.asarray`), the
   annotated planes are found and chosen, and one new lazy item per plane is created.
   The mask is then dropped again.
2. **Loading**, later, when a plane item is loaded: its loader (`_xy_raw`/`_xy_mask` or
   `_ortho_raw`/`_ortho_mask`) takes the plane out of the volume, stretches it if needed
   and relabels the mask.

> [!IMPORTANT]
> **The volume cache (`_LastVolume`).** A volume yields many planes, but should be read
> only once. The plane loaders therefore get their volume through two one-slot caches,
> `_last_raw` and `_last_mask`:
>
> - the cache is keyed by the *identity* of the original item's loader (`item.load_raw`):
>   every plane of one volume keeps a reference to that same original item, so they all
>   ask for the same loader object and all but the first get the cached volume;
> - the cached volume is NumPy: a lazy zarr volume is fetched whole, once, not once per
>   plane;
> - a new volume replaces the previous one, which is released first, so at most one raw
>   and one mask volume are in memory while loading;
> - `materialize()` calls `clear()` on both caches when loading is done.
>
> This works because the planes of one volume come one after another in the list. Shuffle
> the plane list before loading and every plane re-reads its whole volume: still correct,
> but slow. Shuffling the list of *volumes* before cutting is fine.

> [!NOTE]
> **Planes are copies.** The raw loaders return a copy of the plane, not a NumPy view
> into the cached volume: a view would keep its whole volume alive for as long as the
> plane exists, i.e. during the whole training.

> [!TIP]
> **Helpers.**
> - `split_disconnected(mask)` (scikit-image's `label()`, as `make_train.py` intends to
>   use it): a cell cut by a plane can fall apart into pieces; cellpose computes one flow
>   field per label, so every piece gets its own label. Both functions apply it to every
>   plane. cellpose's training itself does not split pieces (`labels_to_flows()` only
>   renumbers labels), so this has to happen here.
> - `_linear_rows()` stretches an image plane along its rows with OpenCV's linear
>   interpolation, as cellpose resizes, casting dtypes OpenCV cannot handle to float32.
> - `_nearest_rows()` stretches a mask plane with exact nearest-neighbour row picking in
>   NumPy, so labels of any integer dtype stay labels.

> [!NOTE]
> **Deviations from `make_train.py`.** Planes are picked only among annotated ones (the
> GUI tool makes images to *be* annotated); the anisotropy comes with each volume, not
> once for all; an anisotropy below 1 is an error, not ignored; planes are not cropped, because cellpose's training cuts its own random
> crops from every image, every epoch; and masks are really relabelled: in `make_train.py`
> the only call that saves the masks sits in the `except ImportError:` branch of the
> relabelling, so with scikit-image installed the relabelled crop is dropped (no masks
> are written), and without it the masks are saved unrelabelled.

> [!TIP]
> **Which one?** `ortho_planes()` gives the network views across Z too, which helps 3D
> segmentation. For data annotated in only a few XY planes, such as most CTC GT 3D
> datasets, ZY/ZX planes would show the annotated cells as thin stripes and everything
> else as background: use `xy_planes()` there.

## 3. Loading: items → NumPy

- **`TrainItem.load()`** calls the two loaders, turns the results into NumPy and checks
  them with `validate()`. Errors while reading become a `DataError` naming the item.
- **`materialize(items, what="data")`** loads all items in order into two lists, images
  and masks, as cellpose's `train_seg` takes them, then clears the volume caches and logs
  the size of what it loaded (`dataset_stats()`, headed by `what`; `train()` passes
  "training data" and "test data").
- **`dataset_stats(images, masks)`** returns a `DatasetStats`: the number of images, the
  total number of pixels, the shape of the largest image, the bytes of the images and
  masks as loaded, and `cellpose_bytes`, an estimate of what `train_seg` adds on top.
- **`validate(image, mask)`** is the data contract: 2D or 3D, the same shape, a raw image
  of an integer or (finite) float dtype in any value range, an integer mask without
  negative labels. It lists every problem found, not just the first.

> [!NOTE]
> **No normalization here.** Raw images keep their own dtype and value range; cellpose
> normalizes every image itself (by default its 1st and 99th intensity percentiles become
> 0 and 1). That is why sources with different dtypes and ranges can be mixed freely.

> [!NOTE]
> **What is in memory when.** Before `train()`: nothing but the items. While loading: the
> planes loaded so far, plus one raw and one mask volume in the cache. After loading:
> only the planes. Then cellpose adds its own normalized copies and flow fields: each
> image as 3-channel float32 and each mask as 4-channel float32 flow targets, 28 bytes per
> pixel (`DatasetStats.cellpose_bytes`), all in host RAM.
>
> **And on the GPU?** Not the dataset: the network, one batch of random crops
> (`batch_size` × 3 × 256 × 256 for cpsam) and, while the flow targets are computed before
> training, one image at a time. So the total pixel count limits host RAM, while on the
> GPU it is the largest single image and `batch_size` that count.

## 4. Models

- **`load_builtin_model(name="cpsam_v2", gpu=0)`**: an official cellpose model, downloaded
  on first use into `~/.cellpose/models` (or `$CELLPOSE_LOCAL_MODELS_PATH`);
  `builtin_model_names()` lists the names.
- **`load_model(path, gpu=0)`**: a model file, e.g. one saved by `train()` to
  `<save_path>/models/<model_name>`.

Both return a `cellpose.models.CellposeModel`, the object `train()` and `segment()` take.

> [!NOTE]
> **Why not just `CellposeModel(pretrained_model=...)`?** Given a path that does not
> exist, cellpose silently falls back to its default model. `load_model()` raises a
> `ModelError` instead, listing the files that are there; a folder instead of a file is
> refused the same way.

## 5. Training and segmentation

- **`train(model, train_items, test_items=None, *, gpu=None, min_train_masks=5, **kwargs)`**:
  1. moves the model to CUDA card `gpu` (see the box below),
  2. creates `save_path` if needed (cellpose creates only its `models/` subfolder),
  3. loads the items with `materialize()` and refuses any that are still 3D,
  4. calls cellpose's `train_seg()` with the NumPy lists; other keyword arguments
     (`n_epochs`, `learning_rate`, `save_path`, `model_name`, ...) go to it unchanged,
  5. on a CUDA card, logs the peak GPU memory PyTorch used during training (allocated
     by tensors and reserved by PyTorch, and the card's total), also when training
     fails, e.g. running out of GPU memory (`_gpu_peak_memory()`).

  It returns what `train_seg` returns: the saved model file, train losses, test losses.
- **`segment(model, image, normalize=True, *, gpu=None, **kwargs)`**: one 2D or 3D NumPy
  image in, its instance mask out. A 3D image is segmented in 3D by default (`z_axis=0`,
  `do_3D=True`; pass `anisotropy`, e.g. the item's own `item.anisotropy`), other keyword
  arguments go to cellpose's `eval()`.

> [!NOTE]
> **Arguments `train()` refuses.** It passes the data itself, so it refuses `train_data`,
> `test_data` and the like, and also the `*_files` ones: given file names, cellpose
> would write `*_flows.tif` files next to your data.

> [!NOTE]
> **`min_train_masks`.** cellpose drops (with a warning) training images with fewer
> cells than this, 5 by default. ZY/ZX planes often hold only a few cells; pass
> `min_train_masks=1` to keep them.

> [!NOTE]
> **Why `segment()` passes `normalize` explicitly.** cellpose remembers the last
> `normalize` value it was given in a module-wide default, so a call without it may
> silently use a setting from an earlier call. Use the same setting as in training.

> [!TIP]
> **GPU helpers.** `gpu` is the zero-based index of a CUDA card; `None` leaves the model
> where it is (model loaders: `None` means the CPU). `_cuda_device()` checks the index
> and, if it is out of range, lists the visible cards. `_to_gpu()` moves the model's
> network and records the device in the model, which cellpose uses for post-processing;
> it does nothing if the model is already on that card. The model stays on the card
> afterwards.

## Errors

| exception | raised when |
|---|---|
| `DataError` (a `ValueError`) | data cannot be found, paired, read, or breaks the data contract (including a 3D item without a valid anisotropy in `ortho_planes()`); the message names the offending file, URL or item and lists all problems found |
| `ModelError` (a `ValueError`) | a model file or name cannot be found or loaded |
| `ValueError` / `TypeError` | invalid arguments, e.g. a wrong `gpu`, `anisotropy` or orientation |

> [!TIP]
> **See what is going on.** The module logs through the `cellpose_data` logger, at INFO
> level. Python shows INFO messages only once logging is configured, e.g. with
> `logging.basicConfig(level=logging.INFO)`, as the README examples do.
