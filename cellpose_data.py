"""Common training-data layer for cellpose: 2D TIFF folders and OME-Zarr (tyx) -> NumPy.

Both sources produce a list of `TrainItem`s: one annotated 2D plane each, loaded lazily.
Downstream code (`materialize`, `train`, `segment`) does not know where an item came from.

Data contract (checked on every load, violations raise `DataError`):
  - raw image: 2D (Y, X), floating point, finite, every value in [0, 1]; it is used as-is
    (cellpose's own percentile normalization is always switched off) and cast to float32;
  - mask: 2D (Y, X), integer, non-negative; 0 = background, 1..N = instances;
  - raw and mask have the same shape.

Sources:
  - `tiff_items(raw_dir, masks_dir)`: two explicitly given folders of 2D tiffs, paired by the
    last number in each file name (`t005.tif` <-> `man_seg005.tif`). Every mask file yields one
    item; raw files without a mask are ignored.
  - `zarr_items(url, labels_name)`: an OME-Zarr image of shape (Y, X) or (N, Y, X) and its label
    image at `<url>/labels/<labels_name>`. The leading axis just enumerates same-sized 2D planes
    (whatever its name); planes whose labels are all zero are taken as not annotated and skipped.
    `url` may be a local path or a remote one (e.g. `s3://...`, with `storage_options`).
"""

from __future__ import annotations

import functools
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from tqdm import tqdm

logger = logging.getLogger(__name__)

TIFF_SUFFIXES = (".tif", ".tiff")
# the last run of digits in a file name, extension excluded (`man_seg005.tif` -> "005")
_LAST_NUMBER = re.compile(r"(\d+)\D*$")
# how many offending entries an error message lists before abbreviating
_MAX_LISTED = 10


class DataError(ValueError):
    """Training data that violates the data contract or cannot be paired/found."""


@dataclass(frozen=True)
class TrainItem:
    """One annotated 2D plane: a raw image and its instance mask, loaded on demand."""

    source: str  # human-readable origin, used in logs and error messages
    key: int  # pairing key: the file-name number (tiff) or the leading-axis index (zarr)
    load_raw: Callable[[], Any]
    load_mask: Callable[[], Any]

    def load(self) -> tuple[np.ndarray, np.ndarray]:
        """Read and validate; returns (float32 image (Y, X), integer mask (Y, X))."""
        try:
            image = np.asarray(self.load_raw())
            mask = np.asarray(self.load_mask())
        except Exception as e:
            raise DataError(f"Failed to read training item {self.source}: {e!r}") from e
        return validate(image, mask, self.source)


def _listing(things: Sequence[Any]) -> str:
    shown = ", ".join(str(t) for t in things[:_MAX_LISTED])
    return shown + (f", ... ({len(things)} in total)" if len(things) > _MAX_LISTED else "")


def validate(image: np.ndarray, mask: np.ndarray, source: str = "<array>") -> tuple[np.ndarray, np.ndarray]:
    """Check one raw/mask pair against the data contract; return (float32 image, mask).

    Raises `DataError` listing every problem found, not only the first one.
    """
    problems: list[str] = []
    if image.ndim != 2:
        problems.append(
            f"raw image must be 2D (Y, X) but has shape {image.shape}; 3D data and channels must "
            "be split into 2D planes before training"
        )
    if mask.ndim != 2:
        problems.append(f"mask must be 2D (Y, X) but has shape {mask.shape}")
    if image.ndim == 2 and mask.ndim == 2 and image.shape != mask.shape:
        problems.append(f"raw image shape {image.shape} differs from mask shape {mask.shape}")

    if image.dtype.kind != "f":
        problems.append(
            f"raw image must be floating point with values in [0, 1] but has dtype {image.dtype}"
            + (
                f" (values {image.min()}..{image.max()}); normalize it to [0, 1] before training"
                if image.size and image.dtype.kind in "iub"
                else ""
            )
        )
    elif image.size:
        finite = np.isfinite(image)
        if not finite.all():
            problems.append(f"raw image contains {(~finite).sum()} NaN/inf values")
        values = image[finite]
        if values.size:
            low, high = values.min(), values.max()
            outside = int(((values < 0) | (values > 1)).sum())
            if outside:
                problems.append(
                    f"raw image values must be in [0, 1] but range over [{low:.6g}, {high:.6g}]; "
                    f"{outside} of {image.size} pixels ({100 * outside / image.size:.3g}%) are "
                    "outside"
                )

    if mask.dtype.kind not in "iu":
        problems.append(f"mask must have an integer dtype (instance labels) but has {mask.dtype}")
    elif mask.size and mask.dtype.kind == "i" and mask.min() < 0:
        problems.append(f"mask contains negative labels (min {mask.min()})")

    if problems:
        details = "\n".join(f"  - {p}" for p in problems)
        raise DataError(
            f"Invalid training item {source}:\n{details}\n"
            f"  (raw: shape {image.shape}, dtype {image.dtype}; "
            f"mask: shape {mask.shape}, dtype {mask.dtype})"
        )
    return image.astype(np.float32, copy=False), mask


# --------------------------------------------------------------------------- TIFF folders


def file_number(path: Path) -> int:
    """The last number in a file name, extension excluded (`man_seg005.tif` -> 5)."""
    stem = path.name
    for suffix in TIFF_SUFFIXES:
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    match = _LAST_NUMBER.search(stem)
    if match is None:
        raise DataError(f"Cannot pair {path}: its file name contains no number")
    return int(match.group(1))


def _numbered_tiffs(folder: Path, role: str) -> dict[int, Path]:
    if not folder.is_dir():
        raise DataError(f"The {role} folder {folder} does not exist or is not a folder")
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in TIFF_SUFFIXES)
    if not files:
        raise DataError(f"The {role} folder {folder} contains no .tif/.tiff files")

    by_number: dict[int, list[Path]] = {}
    for f in files:
        by_number.setdefault(file_number(f), []).append(f)
    clashes = [f"{n}: {', '.join(p.name for p in ps)}" for n, ps in by_number.items() if len(ps) > 1]
    if clashes:
        raise DataError(
            f"Ambiguous pairing in the {role} folder {folder}: several files end with the same "
            f"number ({_listing(clashes)})"
        )
    return {n: ps[0] for n, ps in sorted(by_number.items())}


def tiff_items(raw_dir: str | Path, masks_dir: str | Path) -> list[TrainItem]:
    """One item per mask tiff in `masks_dir`, paired with the raw tiff with the same number."""
    raw = _numbered_tiffs(Path(raw_dir), "raw images")
    masks = _numbered_tiffs(Path(masks_dir), "masks")

    unpaired = [masks[n].name for n in masks if n not in raw]
    if unpaired:
        raise DataError(
            f"{len(unpaired)} mask file(s) in {masks_dir} have no raw image with the same number "
            f"in {raw_dir}: {_listing(unpaired)}"
        )
    logger.info(
        "%d mask(s) in %s paired with raw images in %s (%d raw images unused)",
        len(masks), masks_dir, raw_dir, len(raw) - len(masks),
    )
    return [
        TrainItem(
            source=f"{raw[n]} + {masks[n]}",
            key=n,
            load_raw=functools.partial(tifffile.imread, raw[n]),
            load_mask=functools.partial(tifffile.imread, masks[n]),
        )
        for n in masks
    ]


# --------------------------------------------------------------------------- OME-Zarr


def _open_full_resolution(url: str, storage_options: dict | None, role: str):
    import ngff_zarr as nz

    try:
        multiscales = nz.from_ngff_zarr(url, storage_options=storage_options)
    except Exception as e:
        hint = ""
        if role.startswith("label"):
            labels_dir = Path(url).parent
            if "://" not in url and labels_dir.is_dir():
                found = sorted(p.name for p in labels_dir.iterdir() if p.is_dir())
                hint = f"\n  label images present in {labels_dir}: {found or 'none'}"
        raise DataError(f"Cannot open the {role} OME-Zarr at {url}: {e}{hint}") from e
    return multiscales.images[0]  # level 0 = full resolution


def _plane(array, index: int | None):
    return array if index is None else array[index]


def zarr_items(
    url: str | Path, labels_name: str, storage_options: dict | None = None
) -> list[TrainItem]:
    """One item per annotated plane of an OME-Zarr image and its label image `labels_name`.

    The image and its labels must have the same shape, either (Y, X) or (N, Y, X). Planes whose
    labels are all zero count as not annotated and are skipped (cellpose could not learn from an
    empty mask anyway).
    """
    url = str(url).rstrip("/")
    labels_url = f"{url}/labels/{labels_name}"
    raw = _open_full_resolution(url, storage_options, "raw image")
    labels = _open_full_resolution(labels_url, storage_options, f"labels {labels_name!r}")

    if raw.data.ndim not in (2, 3):
        raise DataError(
            f"The raw image at {url} has dims {raw.dims} and shape {raw.data.shape}; expected "
            "(Y, X) or (N, Y, X) with N enumerating 2D planes"
        )
    if labels.data.shape != raw.data.shape:
        raise DataError(
            f"The labels at {labels_url} have shape {labels.data.shape} (dims {labels.dims}) but "
            f"the raw image at {url} has shape {raw.data.shape} (dims {raw.dims})"
        )

    if raw.data.ndim == 2:
        indices: list[int | None] = [None] if np.asarray(labels.data.any().compute()) else []
    else:
        # one pass over the labels to find the annotated planes
        annotated = np.asarray((labels.data != 0).any(axis=(1, 2)).compute())
        indices = [int(i) for i in np.flatnonzero(annotated)]
        logger.info(
            "%d of %d planes annotated in %s (axis %r)",
            len(indices), raw.data.shape[0], labels_url, raw.dims[0],
        )
    if not indices:
        raise DataError(f"The labels at {labels_url} are all zero: nothing to train on")

    return [
        TrainItem(
            source=f"{url} [{raw.dims[0]}={i}] + labels/{labels_name}" if i is not None else url,
            key=0 if i is None else i,
            load_raw=functools.partial(_plane, raw.data, i),
            load_mask=functools.partial(_plane, labels.data, i),
        )
        for i in indices
    ]


# --------------------------------------------------------------------------- to cellpose


def materialize(
    items: Sequence[TrainItem], progress: bool = True
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Load and validate all items: (images, masks) as cellpose's `train_seg` takes them."""
    if not items:
        raise DataError("No training items given")
    images, masks = [], []
    for item in tqdm(items, desc="loading", unit="plane", disable=not progress):
        image, mask = item.load()
        images.append(image)
        masks.append(mask)
    return images, masks


# arguments that `train` sets itself; passing them would break the no-normalization contract
# or make cellpose write `*_flows.tif` files next to the inputs
_RESERVED_TRAIN_ARGS = (
    "train_data", "train_labels", "test_data", "test_labels", "normalize",
    "train_files", "train_labels_files", "test_files", "test_labels_files", "load_files",
)


def train(
    model,
    train_items: Sequence[TrainItem],
    test_items: Sequence[TrainItem] | None = None,
    *,
    min_train_masks: int = 5,
    **train_seg_kwargs: Any,
):
    """Train `model` (a `cellpose.models.CellposeModel`) on the items, without normalization.

    `min_train_masks`: cellpose drops (with a warning) training planes with fewer instances.
    Other keyword arguments go to `cellpose.train.train_seg` (n_epochs, learning_rate,
    batch_size, save_path, model_name, ...). Returns what `train_seg` returns:
    (model file path, train losses, test losses).
    """
    from cellpose import train as cp_train

    reserved = sorted(set(train_seg_kwargs) & set(_RESERVED_TRAIN_ARGS))
    if reserved:
        raise TypeError(f"train() sets these arguments itself, do not pass them: {reserved}")

    if train_seg_kwargs.get("save_path") is not None:  # cellpose only creates `<save_path>/models`
        Path(train_seg_kwargs["save_path"]).mkdir(parents=True, exist_ok=True)

    train_data, train_labels = materialize(train_items)
    test_data, test_labels = materialize(test_items) if test_items else (None, None)
    return cp_train.train_seg(
        model.net,
        train_data=train_data,
        train_labels=train_labels,
        test_data=test_data,
        test_labels=test_labels,
        normalize=False,
        min_train_masks=min_train_masks,
        **train_seg_kwargs,
    )


def segment(model, image: np.ndarray, **eval_kwargs: Any) -> np.ndarray:
    """Segment one 2D [0, 1] float image without normalization; returns the instance mask."""
    if "normalize" in eval_kwargs:
        raise TypeError("segment() always runs without normalization; do not pass `normalize`")
    image = np.asarray(image)
    dummy_mask = np.zeros(image.shape[-2:] if image.ndim >= 2 else (1, 1), np.uint8)
    validate(image, dummy_mask, "image to segment")
    masks, _flows, _styles = model.eval(image.astype(np.float32, copy=False), normalize=False, **eval_kwargs)
    return masks
