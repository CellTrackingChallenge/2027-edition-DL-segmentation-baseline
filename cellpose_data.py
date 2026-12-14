"""Common training-data layer for cellpose: TIFF folders and OME-Zarr -> NumPy, 2D or 3D.

Both sources produce a list of `TrainItem`s: one annotated 2D or 3D image each, loaded lazily.
Downstream code (`materialize`, `train`, `segment`) does not know where an item came from.

Data contract (checked on every load, violations raise `DataError`):
  - raw image: 2D (Y, X) or 3D (Z, Y, X), integer or floating point (finite), in any value
    range; it is kept in its own dtype and normalized by cellpose itself (by default each image
    is scaled so that its 1st and 99th intensity percentiles become 0 and 1);
  - mask: same dimensionality, integer, non-negative; 0 = background, 1..N = instances;
  - raw and mask have the same shape.

Sources:
  - `tiff_items(raw_dir, masks_dir, metadata_csv)`: two explicitly given folders of tiffs, each
    tiff one 2D or 3D image, paired by the last number in each file name (`t005.tif` <->
    `man_seg005.tif`). Every mask file yields one item; raw files without a mask are ignored.
    Every image's size and voxel size, hence its anisotropy, comes from a metadata CSV
    (`read_tiff_metadata()`).
  - `zarr_items(url, labels_name)`: the full resolution of the first multiscale of an OME-Zarr
    image, of shape (N, Y, X) for a series of 2D images or (N, Z, Y, X) for a series of 3D
    images (N = 1 for a single image), and its label image at `<url>/labels/<labels_name>`. The
    leading axis just enumerates same-sized images (whatever its name); images whose labels are
    all zero are taken as not annotated and skipped. `url` may be a local path or a remote one
    (e.g. `s3://...`, with `storage_options`). The anisotropy of 3D images is read from the
    OME-Zarr metadata (voxel size along Z / along Y).

Every item carries its own `anisotropy` (None for 2D images); `ortho_planes()` uses it.

A third source, `npz_items(path)`, reads back items saved with `save_npz(path, items)`: one NumPy
`.npz` file with all the loaded images and masks, e.g. of a dataset prepared once and trained
on repeatedly.

Cellpose trains on 2D images only: `train()` refuses 3D items, which have to be broken into 2D
planes before training, e.g. with `xy_planes(items)`, or `ortho_planes(items)` that prepares
YX, ZY and ZX planes as cellpose's GUI tool `make_train.py` does. `segment()` takes both 2D and
3D images.

Models for `train()` and `segment()`: `load_builtin_model(name)` for an official cellpose model
(`builtin_model_names()`), `load_model(path)` for a model file, e.g. one saved by `train()`.

Loading and preparing the data needs neither cellpose nor PyTorch (the pixi environment
`data`); the models, `train()` and `segment()` do, and say so if they are missing.
"""

from __future__ import annotations

import contextlib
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


def show_verbose_logs():
    logging.basicConfig()
    logging.getLogger("cellpose_data").setLevel(level=logging.INFO)


# ------------------------------------ TrainItem - raw+mask pair ---------------------------------------


class DataError(ValueError):
    """Training data that violates the data contract or cannot be paired/found."""


@dataclass(frozen=True)
class TrainItem:
    """One annotated 2D or 3D image: a raw image and its instance mask, loaded on demand."""

    source: str  # human-readable origin, used in logs and error messages
    key: int  # pairing key: the file-name number (tiff) or the leading-axis index (zarr)
    load_raw: Callable[[], Any]
    load_mask: Callable[[], Any]
    # Z voxel size / XY pixel size of a 3D image (e.g. 5.0 for 1 um in YX and 5 um in Z), used by
    # `ortho_planes()`; None where not known or not applicable (2D images, already cut planes)
    anisotropy: float | None = None

    def load(self) -> tuple[np.ndarray, np.ndarray]:
        """Read and validate; returns (image, integer mask), both (Y, X) or (Z, Y, X)."""
        try:
            image = np.asarray(self.load_raw())
            mask = np.asarray(self.load_mask())
        except DataError:
            raise
        except Exception as e:
            raise DataError(f"Failed to read training item {self.source}: {e!r}") from e
        return validate(image, mask, self.source)


def validate(image: np.ndarray, mask: np.ndarray, source: str = "<array>") -> tuple[np.ndarray, np.ndarray]:
    """Check one raw/mask pair against the data contract; return them unchanged.

    Raises `DataError` listing every problem found, not only the first one.
    """
    problems: list[str] = []
    if image.ndim not in (2, 3):
        problems.append(
            f"raw image must be 2D (Y, X) or 3D (Z, Y, X) but has shape {image.shape}; "
            "channels and time series are not supported"
        )
    if mask.ndim not in (2, 3):
        problems.append(f"mask must be 2D (Y, X) or 3D (Z, Y, X) but has shape {mask.shape}")
    if image.shape != mask.shape and image.ndim in (2, 3) and mask.ndim in (2, 3):
        problems.append(f"raw image shape {image.shape} differs from mask shape {mask.shape}")

    if image.dtype.kind not in "iuf":
        problems.append(
            f"raw image must have an integer or floating point dtype but has {image.dtype}"
        )
    elif image.dtype.kind == "f" and image.size:
        finite = np.isfinite(image)
        if not finite.all():
            problems.append(
                f"raw image contains {(~finite).sum()} NaN/inf values of {image.size} pixels"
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
    return image, mask


# ------------------------------------ TIFF business ---------------------------------------


TIFF_SUFFIXES = (".tif", ".tiff")

# the last run of digits in a file name, extension excluded (`man_seg005.tif` -> "005")
_LAST_NUMBER = re.compile(r"(\d+)\D*$")

# how many offending entries an error message lists before abbreviating
_MAX_LISTED = 10


def _check_anisotropy(anisotropy: Any, what: str) -> None:
    if anisotropy is None or not np.isfinite(anisotropy) or anisotropy < 1.0:
        raise DataError(
            f"{what}: anisotropy must be >= 1.0 (Z voxel size / XY pixel size), got {anisotropy}; "
            "cellpose only upsamples Z"
        )


def _listing(things: Sequence[Any]) -> str:
    shown = ", ".join(str(t) for t in things[:_MAX_LISTED])
    return shown + (f", ... ({len(things)} in total)" if len(things) > _MAX_LISTED else "")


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


_METADATA_COLUMNS = ("image", "mask", "size_xyz_voxels", "voxel_size_xyz_um")


@dataclass(frozen=True)
class TiffMetadata:
    """One row of a TIFF metadata CSV: one image, its mask, its size and voxel size."""

    image: str  # file name of the raw image (no folder)
    mask: str  # file name of its mask (no folder)
    size_xyz: tuple[int, ...]  # image size in voxels along X, Y (and Z for 3D)
    voxel_size_xyz: tuple[float, ...]  # voxel size in micrometers along X, Y (and Z for 3D)
    line: int  # line number in the CSV, for error messages

    @property
    def shape(self) -> tuple[int, ...]:
        """The array shape the image must have: (Y, X) or (Z, Y, X)."""
        return tuple(reversed(self.size_xyz))

    @property
    def anisotropy(self) -> float | None:
        """Z voxel size / Y voxel size for a 3D image (as `zarr_items()` computes it), else None."""
        if len(self.voxel_size_xyz) < 3:
            return None
        return self.voxel_size_xyz[2] / self.voxel_size_xyz[1]


def _xyz(text: str, kind: type) -> tuple:
    values = tuple(kind(v) for v in text.lower().split("x"))
    if len(values) not in (2, 3) or not all(np.isfinite(v) and v > 0 for v in values):
        raise ValueError
    return values


def read_tiff_metadata(csv_path: str | Path) -> dict[str, TiffMetadata]:
    """Read a TIFF metadata CSV; returns its rows keyed by the raw image's file name.

    The file is text with fields separated by `:` (spaces around them are ignored), a header
    line first, then one line per image; blank lines are skipped:

        image : mask : size_xyz_voxels : voxel_size_xyz_um
        t0000.tif : mask0000.tif : 512x512x30 : 0.124x0.124x0.200
        t0001.tif : mask0001.tif : 512x512 : 0.124x0.124

    Sizes (in voxels) and voxel sizes (in micrometers) are given along X, Y and, for a 3D image,
    Z, joined by `x`. Raises `DataError` listing every problem found. A warning is logged for
    images whose X and Y voxel sizes differ (unequal XY sampling is not corrected for).
    """
    path = Path(csv_path)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as e:
        raise DataError(f"Cannot read the TIFF metadata file {path}: {e}") from e

    numbered = [(n, line) for n, line in enumerate(lines, start=1) if line.strip()]
    if not numbered:
        raise DataError(f"The TIFF metadata file {path} is empty")
    header_line, header = numbered[0]
    if tuple(f.strip().lower() for f in header.split(":")) != _METADATA_COLUMNS:
        raise DataError(
            f"The TIFF metadata file {path}, line {header_line}: expected the header "
            f"{' : '.join(_METADATA_COLUMNS)!r}, got {header.strip()!r}"
        )

    rows: dict[str, TiffMetadata] = {}
    masks_seen: dict[str, int] = {}
    problems: list[str] = []
    uneven_xy: list[str] = []
    for n, line in numbered[1:]:
        fields = [f.strip() for f in line.split(":")]
        if len(fields) != len(_METADATA_COLUMNS) or not fields[0] or not fields[1]:
            problems.append(f"line {n}: expected {len(_METADATA_COLUMNS)} non-empty fields "
                            f"separated by ':', got {line.strip()!r}")
            continue
        image, mask, size_text, voxel_text = fields
        try:
            size = _xyz(size_text, int)
            voxel = _xyz(voxel_text, float)
        except ValueError:
            problems.append(f"line {n}: sizes must be 2 or 3 positive numbers joined by 'x' "
                            f"(e.g. 512x512x30 and 0.124x0.124x0.2), got {size_text!r} and {voxel_text!r}")
            continue
        if len(size) != len(voxel):
            problems.append(f"line {n}: {size_text!r} and {voxel_text!r} differ in the number of axes")
            continue
        if image in rows:
            problems.append(f"line {n}: image {image!r} already listed on line {rows[image].line}")
            continue
        if mask in masks_seen:
            problems.append(f"line {n}: mask {mask!r} already listed on line {masks_seen[mask]}")
            continue
        rows[image] = TiffMetadata(image, mask, size, voxel, n)
        masks_seen[mask] = n
        if not np.isclose(voxel[0], voxel[1]):
            uneven_xy.append(image)

    if problems:
        raise DataError(f"Invalid TIFF metadata file {path}:\n  " + "\n  ".join(problems))
    if uneven_xy:
        logger.warning(
            "%s: X and Y voxel sizes differ for %d image(s), the anisotropy is taken relative to Y, "
            "unequal XY sampling is not corrected for: %s",
            path, len(uneven_xy), _listing(uneven_xy),
        )
    return rows


def _read_tiff(path: Path, shape: tuple[int, ...], csv_path: Path, line: int):
    data = tifffile.imread(path)
    if tuple(data.shape) != shape:
        raise DataError(
            f"{path} has shape {tuple(data.shape)}, but {csv_path} (line {line}) gives its size as "
            f"{'x'.join(str(s) for s in reversed(shape))} (X, Y, Z), i.e. shape {shape}"
        )
    return data


def tiff_items(raw_dir: str | Path, masks_dir: str | Path, metadata_csv: str | Path) -> list[TrainItem]:
    """One item per mask tiff in `masks_dir`, paired with the raw tiff with the same number.

    TIFFs do not carry their voxel size reliably, so it comes from `metadata_csv` (see
    `read_tiff_metadata()`): every paired raw image must have a row there, naming the same mask
    file, else `DataError`. Each item gets the row's anisotropy (None for 2D images), and on
    loading, the raw image and the mask must have the size the row gives.
    """
    metadata_csv = Path(metadata_csv)
    metadata = read_tiff_metadata(metadata_csv)
    raw = _numbered_tiffs(Path(raw_dir), "raw images")
    masks = _numbered_tiffs(Path(masks_dir), "masks")

    unpaired = [masks[n].name for n in masks if n not in raw]
    if unpaired:
        raise DataError(
            f"{len(unpaired)} mask file(s) in {masks_dir} have no raw image with the same number "
            f"in {raw_dir}: {_listing(unpaired)}"
        )
    missing = [raw[n].name for n in masks if raw[n].name not in metadata]
    mismatched = [
        f"{raw[n].name} pairs with {masks[n].name}, but line {row.line} names {row.mask}"
        for n in masks
        if (row := metadata.get(raw[n].name)) is not None and row.mask != masks[n].name
    ]
    if missing or mismatched:
        problems = []
        if missing:
            problems.append(f"{len(missing)} raw image(s) not listed: {_listing(missing)}")
        if mismatched:
            problems.append(f"{len(mismatched)} mask(s) differ from the pairing by number: {_listing(mismatched)}")
        raise DataError(f"The TIFF metadata file {metadata_csv} does not match the files in "
                        f"{raw_dir} and {masks_dir}:\n  " + "\n  ".join(problems))
    logger.info(
        "%d mask(s) in %s paired with raw images in %s (%d raw images unused), metadata from %s",
        len(masks), masks_dir, raw_dir, len(raw) - len(masks), metadata_csv,
    )
    items = []
    for n in masks:
        row = metadata[raw[n].name]
        items.append(
            TrainItem(
                source=f"{raw[n]} + {masks[n]}",
                key=n,
                load_raw=functools.partial(_read_tiff, raw[n], row.shape, metadata_csv, row.line),
                load_mask=functools.partial(_read_tiff, masks[n], row.shape, metadata_csv, row.line),
                anisotropy=row.anisotropy,
            )
        )
    return items


# ------------------------------------ OME-Zarr business ---------------------------------------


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


# this is here for the lazy evaluation in which it is better to
# remember "what is to be done" rather than remembering the result itself
def _image_at(array, index: int):
    return array[index]


def zarr_items(
    url: str | Path, labels_name: str, storage_options: dict | None = None
) -> list[TrainItem]:
    """One item per annotated image of an OME-Zarr image and its label image `labels_name`.

    The image and its labels must have the same shape: (N, Y, X) for N 2D images or
    (N, Z, Y, X) for N 3D images; a single image still comes with N = 1. Images whose labels are
    all zero count as not annotated and are skipped (cellpose could not learn from an empty mask
    anyway). For 3D images, every item's `anisotropy` is the voxel size along Z divided by the one
    along Y, from the OME-Zarr metadata (a warning is logged if the Y and X voxel sizes differ);
    for 2D images it is None.
    """
    url = str(url).rstrip("/")
    labels_url = f"{url}/labels/{labels_name}"
    raw = _open_full_resolution(url, storage_options, "raw image")
    labels = _open_full_resolution(labels_url, storage_options, f"labels {labels_name!r}")

    if raw.data.ndim not in (3, 4):
        raise DataError(
            f"The raw image at {url} has dims {raw.dims} and shape {raw.data.shape}; expected "
            "3 dims (N, Y, X) for a series of 2D images or 4 dims (N, Z, Y, X) for a series of "
            "3D images, the leading axis enumerating the images (also for a single image, N = 1)"
        )
    if labels.data.shape != raw.data.shape:
        raise DataError(
            f"The labels at {labels_url} have shape {labels.data.shape} (dims {labels.dims}) but "
            f"the raw image at {url} has shape {raw.data.shape} (dims {raw.dims})"
        )

    anisotropy = None
    if raw.data.ndim == 4:
        _n, z_dim, y_dim, x_dim = raw.dims
        z_size, y_size, x_size = (float(raw.scale.get(d, 1.0)) for d in (z_dim, y_dim, x_dim))
        anisotropy = z_size / y_size
        if not np.isclose(y_size, x_size):
            logger.warning(
                "%s: voxel sizes along %r (%g) and %r (%g) differ; the anisotropy %g is taken "
                "relative to %r, unequal XY sampling is not corrected for",
                url, y_dim, y_size, x_dim, x_size, anisotropy, y_dim,
            )

    # one pass over the labels to find the annotated images
    image_axes = tuple(range(1, labels.data.ndim))
    annotated = np.asarray((labels.data != 0).any(axis=image_axes).compute())
    indices = [int(i) for i in np.flatnonzero(annotated)]
    logger.info(
        "%d of %d %dD images annotated in %s (axis %r)%s",
        len(indices), raw.data.shape[0], raw.data.ndim - 1, labels_url, raw.dims[0],
        "" if anisotropy is None else f", anisotropy {anisotropy:g}",
    )
    if not indices:
        raise DataError(f"The labels at {labels_url} are all zero: nothing to train on")

    return [
        TrainItem(
            source=f"{url} [{raw.dims[0]}={i}] + labels/{labels_name}",
            key=i,
            load_raw=functools.partial(_image_at, raw.data, i),
            load_mask=functools.partial(_image_at, labels.data, i),
            anisotropy=anisotropy,
        )
        for i in indices
    ]


# ------------------------------------ 3D -> 2D ---------------------------------------


class _LastVolume:
    """The most recently loaded volume, so that consecutive planes of it are read only once.

    The volume is held as NumPy: a lazy (dask) zarr volume is read here, whole and once, rather
    than once per plane (a plane may need most of the volume's chunks). The plane loaders return
    copies, never views, so that a loaded plane does not keep its whole volume in memory.
    """

    def __init__(self) -> None:
        self._loader: Callable[[], Any] | None = None
        self._volume: np.ndarray | None = None

    def get(self, loader: Callable[[], Any]) -> np.ndarray:
        if self._loader is not loader:
            self._loader, self._volume = None, None  # release the previous volume first
            self._volume = np.asarray(loader())
            self._loader = loader
        return self._volume

    def clear(self) -> None:
        """Forget the cached volume, freeing its memory."""
        self._loader, self._volume = None, None


_last_raw, _last_mask = _LastVolume(), _LastVolume()


def _xy_raw(item: TrainItem, z: int, shape: tuple[int, ...]):
    # the loading is channeled through the `_LastVolume` cache, which
    # keeps only the most recently loaded _one_ piece of volume
    raw = _last_raw.get(item.load_raw)
    if tuple(raw.shape) != shape:
        raise DataError(
            f"Invalid training item {item.source}: raw image shape {tuple(raw.shape)} differs "
            f"from mask shape {shape}"
        )
    # copy() allows to release the original underlying (and possibly a lot larger) `raw`
    # (otherwise, raw[z] would be a view, which would hold the `raw` loaded in memory)
    return raw[z].copy()


def _xy_mask(item: TrainItem, z: int):
    return split_disconnected(_last_mask.get(item.load_mask)[z])


def xy_planes(items: Sequence[TrainItem], progress: bool = True) -> list[TrainItem]:
    """Break 3D items into one 2D item per XY plane; 2D items are passed through unchanged.

    Each 3D mask is read once here to find its annotated planes; planes whose mask is all zero
    are skipped (as unannotated, the same rule `zarr_items` applies to whole images). Each plane's
    mask is relabelled with `split_disconnected()`, since a cell cut by the plane can fall apart
    into pieces that would otherwise share a label. The planes stay lazy: loading them in order
    reads each raw volume only once (each mask volume twice: here and when loading).
    """
    planes: list[TrainItem] = []
    n_volumes = n_skipped = 0
    for item in tqdm(items, desc="slicing", unit="image", disable=not progress):
        try:
            mask = np.asarray(item.load_mask())  # read once (a zarr volume is lazy until here)
        except Exception as e:
            raise DataError(f"Failed to read the mask of training item {item.source}: {e!r}") from e
        if mask.ndim != 3:
            planes.append(item)  # 2D (or invalid: reported when it is loaded)
            continue
        annotated = np.flatnonzero((mask != 0).any(axis=(1, 2)))
        n_volumes += 1
        n_skipped += mask.shape[0] - len(annotated)
        shape = tuple(mask.shape)
        planes.extend(
            TrainItem(
                source=f"{item.source} [z={z}]",
                key=item.key,
                load_raw=functools.partial(_xy_raw, item, int(z), shape),
                load_mask=functools.partial(_xy_mask, item, int(z)),
            )
            for z in annotated
        )
    logger.info(
        "%d item(s) -> %d 2D item(s): %d volume(s) sliced into XY planes, %d unannotated "
        "plane(s) skipped",
        len(items), len(planes), n_volumes, n_skipped,
    )
    return planes


def split_disconnected(mask: np.ndarray) -> np.ndarray:
    """Give every 8-connected piece of every label its own label (skimage's `label()`, as
    cellpose's `make_train.py` intends: it relabels each crop, but the only call that saves
    the masks sits in its `except ImportError:` branch, so with scikit-image installed the
    relabelled crop is dropped, and without it the masks are saved unrelabelled).

    A cell cut by a plane can fall apart into separate pieces; cellpose computes one flow field
    per label, so the pieces must not share a label. Touching pixels of different labels stay
    apart. Returns labels 1..N, background 0, as uint16 (uint32 if there are more labels).
    """
    from skimage.measure import label

    out = label(mask, background=0, connectivity=mask.ndim)
    return out.astype(np.uint16) if out.max() <= np.iinfo(np.uint16).max else out.astype(np.uint32)


# ------------------------------------ 3D -> YX, ZY, ZX ---------------------------------------


ORIENTATIONS = ("YX", "ZY", "ZX")
# for each orientation: axes order turning a (Z, Y, X) volume into (planes, rows, cols), the
# name of the axis along which the planes are taken, and whether the rows are Z (so get the
# anisotropy upsampling); the same transpositions as cellpose's `gui/make_train.py`
_ORIENTATION_AXES = {"YX": ((0, 1, 2), "z", False), "ZY": ((2, 0, 1), "x", True), "ZX": ((1, 0, 2), "y", True)}


def _nearest_rows(mask_plane: np.ndarray, rows: int) -> np.ndarray:
    """Nearest-neighbour resize of a 2D label plane along its rows (any integer dtype)."""
    old = mask_plane.shape[0]
    if rows == old:
        return mask_plane
    src = np.minimum(((np.arange(rows) + 0.5) * old / rows).astype(np.intp), old - 1)
    return mask_plane[src]


def _linear_rows(image_plane: np.ndarray, rows: int) -> np.ndarray:
    """Linear resize of a 2D image plane along its rows with OpenCV, as cellpose resizes."""
    if rows == image_plane.shape[0]:
        return image_plane
    import cv2

    if image_plane.dtype not in (np.uint8, np.uint16, np.int16, np.float32, np.float64):
        image_plane = image_plane.astype(np.float32)  # dtypes OpenCV cannot resize
    cols = image_plane.shape[1]
    return cv2.resize(np.ascontiguousarray(image_plane), (cols, rows), interpolation=cv2.INTER_LINEAR)


def _ortho_raw(item: TrainItem, axes, index: int, rows: int, shape: tuple[int, ...]):
    # the loading is channeled through the `_LastVolume` cache, which
    # keeps only the most recently loaded _one_ piece of volume
    raw = _last_raw.get(item.load_raw)
    if tuple(raw.shape) != shape:
        raise DataError(
            f"Invalid training item {item.source}: raw image shape {tuple(raw.shape)} differs "
            f"from mask shape {shape}"
        )
    return _linear_rows(raw.transpose(axes)[index].copy(), rows)


def _ortho_mask(item: TrainItem, axes, index: int, rows: int):
    mask = _last_mask.get(item.load_mask).transpose(axes)[index]
    return split_disconnected(_nearest_rows(mask, rows))


def ortho_planes(
    items: Sequence[TrainItem],
    planes_per_orientation: int | None = 10,
    orientations: Sequence[str] = ORIENTATIONS,
    seed: int = 0,
    progress: bool = True,
) -> list[TrainItem]:
    """Break 3D items into 2D YX, ZY and ZX planes, as cellpose's GUI tool `make_train.py` does.

    For every 3D item and orientation (see `ORIENTATIONS`):
      - `planes_per_orientation` planes are picked at random (None: all of them),
        the default of 10 comes from the cellpose itself;
      - ZY and ZX planes are upsampled along Z by the item's own `anisotropy` (Z voxel size /
        XY pixel size, e.g. 5.0 for 1 um in YX and 5 um in Z): image linearly, mask
        nearest-neighbour; a 3D item without one, or with one below 1.0, raises `DataError`;
      - the mask is relabeled so that each connected piece of a cell is its own instance.
    2D items are passed through unchanged. Unlike `make_train.py`, planes are picked only among
    annotated ones (it makes images to annotate, here the annotation exists already), and they
    are not cropped (cellpose's training cuts its own random crops from every image, every
    epoch). `seed` makes the random choices repeatable. The planes carry no anisotropy (None).
    The planes stay lazy; loading them in order reads each raw volume only once.
    """
    unknown = [o for o in orientations if o not in _ORIENTATION_AXES]
    if unknown or not orientations:
        raise ValueError(f"orientations must be a non-empty subset of {ORIENTATIONS}, got {orientations}")
    if planes_per_orientation is not None and planes_per_orientation < 1:
        raise ValueError(f"planes_per_orientation must be >= 1 or None, got {planes_per_orientation}")

    rng = np.random.default_rng(seed)
    planes: list[TrainItem] = []
    counts = {o: 0 for o in orientations}
    n_volumes = 0
    anisotropies: set[float] = set()
    for item in tqdm(items, desc="slicing", unit="image", disable=not progress):
        try:
            mask = np.asarray(item.load_mask())  # read once (a zarr volume is lazy until here)
            ndim = mask.ndim
        except Exception as e:
            raise DataError(f"Failed to read the mask of training item {item.source}: {e!r}") from e
        if ndim != 3:
            planes.append(item)  # 2D (or invalid: reported when it is loaded)
            continue
        anisotropy = item.anisotropy
        _check_anisotropy(anisotropy, f"Training item {item.source}")
        anisotropies.add(anisotropy)
        n_volumes += 1
        shape = tuple(mask.shape)
        for orientation in orientations:
            axes, plane_axis, rows_are_z = _ORIENTATION_AXES[orientation]
            oriented = mask.transpose(axes)
            annotated = np.flatnonzero((oriented != 0).any(axis=(1, 2)))
            chosen = rng.permutation(annotated)[:planes_per_orientation] # indices of non-empty planes
            rows = oriented.shape[1]
            if rows_are_z and anisotropy > 1.0:
                rows = int(anisotropy * rows)  # as make_train.py does
            counts[orientation] += len(chosen)
            for index in sorted(int(i) for i in chosen):
                planes.append(
                    TrainItem(
                        source=f"{item.source} [{orientation} {plane_axis}={index}]",
                        key=item.key,
                        load_raw=functools.partial(_ortho_raw, item, axes, index, rows, shape),
                        load_mask=functools.partial(_ortho_mask, item, axes, index, rows),
                    )
                )
    logger.info(
        "%d item(s) -> %d 2D item(s): %d volume(s) sliced into %s planes (anisotropy %s)",
        len(items), len(planes), n_volumes,
        ", ".join(f"{n} {o}" for o, n in counts.items()),
        ", ".join(f"{a:g}" for a in sorted(anisotropies)) or "-",
    )
    return planes


# ------------------------------------ to cellpose ---------------------------------------


# host memory cellpose's `train_seg` adds per pixel of training data: each image becomes a
# 3-channel float32 array (12 B) and each mask a 4-channel float32 array of flow targets (16 B)
_CELLPOSE_BYTES_PER_PIXEL = 3 * 4 + 4 * 4
_MiB = 1024**2


@dataclass(frozen=True)
class DatasetStats:
    """How large a loaded dataset is: pixel counts and memory (see `dataset_stats()`)."""

    n_images: int
    n_pixels: int  # all images together (voxels, for 3D images)
    largest_shape: tuple[int, ...]  # shape of the image with the most pixels
    image_bytes: int  # the images as loaded, in their own dtypes
    mask_bytes: int  # the masks as loaded, in their own dtypes

    @property
    def largest_pixels(self) -> int:
        return int(np.prod(self.largest_shape)) if self.largest_shape else 0

    @property
    def loaded_bytes(self) -> int:
        return self.image_bytes + self.mask_bytes

    @property
    def cellpose_bytes(self) -> int:
        """Estimate of the host memory cellpose's `train_seg` adds on top of the loaded data:
        images as 3-channel float32 plus flow targets as 4-channel float32, 28 B per pixel."""
        return self.n_pixels * _CELLPOSE_BYTES_PER_PIXEL

    def __str__(self) -> str:
        return (
            f"{self.n_images} image(s), {self.n_pixels:,} pixels ({self.n_pixels / 1e6:.2f} Mpx), "
            f"largest {'x'.join(map(str, self.largest_shape))} ({self.largest_pixels:,} pixels); "
            f"loaded {self.loaded_bytes / _MiB:.1f} MiB (images {self.image_bytes / _MiB:.1f} + "
            f"masks {self.mask_bytes / _MiB:.1f}), cellpose's train_seg adds "
            f"~{self.cellpose_bytes / _MiB:.1f} MiB more"
        )


def dataset_stats(images: Sequence[np.ndarray], masks: Sequence[np.ndarray]) -> DatasetStats:
    """Pixel counts and memory of loaded images and masks (e.g. from `materialize()`).

    Where the memory goes in cellpose's `train_seg`: the whole dataset stays in host RAM (as
    loaded, plus `cellpose_bytes`); the GPU holds the network, one batch of random crops
    (`batch_size` x 3 x 256 x 256 for cpsam, whatever the dataset size) and, while the flow
    targets are computed before training, one image at a time (so the largest image counts).
    """
    largest = max(images, key=lambda a: a.size, default=None)
    return DatasetStats(
        n_images=len(images),
        n_pixels=int(sum(a.size for a in images)),
        largest_shape=tuple(largest.shape) if largest is not None else (),
        image_bytes=int(sum(a.nbytes for a in images)),
        mask_bytes=int(sum(a.nbytes for a in masks)),
    )


def materialize(
    items: Sequence[TrainItem], progress: bool = True, what: str = "data"
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Load and validate all items: (images, masks) as cellpose's `train_seg` takes them.

    Afterwards, the volumes that the planes of `xy_planes`/`ortho_planes` were cut from are no
    longer held in memory. The size of the loaded data (`dataset_stats()`) is logged at INFO
    level, headed by `what` (e.g. "training data").
    """
    if not items:
        raise DataError("No training items given")
    images, masks = [], []
    try:
        for item in tqdm(items, desc="loading", unit="plane", disable=not progress):
            image, mask = item.load()
            images.append(image)
            masks.append(mask)
    finally:  # loading done (or failed): free the last volumes the plane loaders cached
        _last_raw.clear()
        _last_mask.clear()
    logger.info("%s: %s", what, dataset_stats(images, masks))
    return images, masks


# ------------------------------------ saved datasets (.npz) ---------------------------------------

_NPZ_FORMAT = "cellpose_data npz 1"  # stored in the file, checked when reading it


def _npz_keys(i: int) -> tuple[str, str]:
    return f"image_{i:06d}", f"mask_{i:06d}"


def save_npz(
    path: str | Path,
    items: Sequence[TrainItem],
    compress: bool = False,
    progress: bool = True,
    loaded: tuple[Sequence[np.ndarray], Sequence[np.ndarray]] | None = None,
) -> Path:
    """Load the items (with `materialize()`) and save them into one NumPy `.npz` file.

    The file holds every image and mask in its own dtype and shape, plus each item's `source`,
    `key` and `anisotropy`; no pickle is involved. `npz_items()` reads it back as items, so a
    dataset prepared once (sampled, cut into planes, relabelled) can be trained on again.
    All items are loaded into memory first. `compress=True` makes the file smaller (masks
    compress very well) but writing and reading slower. `.npz` is appended to `path` if missing,
    as NumPy does; returns the path written.

    `loaded`: the (images, masks) that `materialize(items)` returned already, to save those
    instead of loading the items again; they must be in the order of `items`, whose `source`,
    `key` and `anisotropy` are still saved with them. They are checked with `validate()`.
    """
    path = Path(path)
    if path.suffix != ".npz":
        path = path.with_name(path.name + ".npz")
    if loaded is None:
        images, masks = materialize(items, progress=progress, what=f"data to save into {path}")
    else:
        images, masks = loaded
        if not len(images) == len(masks) == len(items):
            raise ValueError(
                f"loaded holds {len(images)} image(s) and {len(masks)} mask(s), "
                f"but {len(items)} item(s) are given: they must be the same items, in the same order"
            )
        if not items:
            raise DataError("No training items given")
        for item, image, mask in zip(items, images, masks):
            validate(np.asarray(image), np.asarray(mask), item.source)
        logger.info("data to save into %s: %s", path, dataset_stats(images, masks))
    arrays: dict[str, np.ndarray] = {}
    for i, (image, mask) in enumerate(zip(images, masks)):
        image_key, mask_key = _npz_keys(i)
        arrays[image_key], arrays[mask_key] = image, mask
    path.parent.mkdir(parents=True, exist_ok=True)
    (np.savez_compressed if compress else np.savez)(
        path,
        format=np.array(_NPZ_FORMAT),
        source=np.array([item.source for item in items], dtype=str),
        key=np.array([item.key for item in items], dtype=np.int64),
        anisotropy=np.array([np.nan if item.anisotropy is None else item.anisotropy for item in items],
                            dtype=np.float64),
        **arrays,
    )
    logger.info("%d item(s) saved into %s (%.1f MiB)", len(items), path, path.stat().st_size / _MiB)
    return path


class _NpzFile:
    """An `.npz` file opened once, on first use, and kept open: opening it for every item would
    read the whole zip directory again each time (slow for files with many arrays)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._npz = None

    def get(self, key: str) -> np.ndarray:
        if self._npz is None:
            self._npz = np.load(self.path)  # allow_pickle=False: never runs code from the file
        return self._npz[key]


def npz_items(path: str | Path) -> list[TrainItem]:
    """One item per image of a file written by `save_npz()`, read lazily.

    Each item keeps the `key` and `anisotropy` it was saved with; its `source` is
    `<path> [<i>] <source it was saved with>`.
    """
    path = Path(path)
    try:
        with np.load(path) as npz:
            files = set(npz.files)
            if "format" not in files or str(npz["format"]) != _NPZ_FORMAT:
                raise DataError(f"{path} was not written by save_npz() (no {_NPZ_FORMAT!r} marker)")
            sources, keys, anisotropies = npz["source"], npz["key"], npz["anisotropy"]
    except DataError:
        raise
    except Exception as e:
        raise DataError(f"Cannot read the saved dataset {path}: {e}") from e
    missing = [k for i in range(len(sources)) for k in _npz_keys(i) if k not in files]
    if missing or not (len(sources) == len(keys) == len(anisotropies)):
        raise DataError(f"The saved dataset {path} is incomplete: missing {_listing(missing)}")

    npz_file = _NpzFile(path)
    logger.info("%d item(s) in %s", len(sources), path)
    return [
        TrainItem(
            source=f"{path} [{i}] {source}",
            key=int(key),
            load_raw=functools.partial(npz_file.get, _npz_keys(i)[0]),
            load_mask=functools.partial(npz_file.get, _npz_keys(i)[1]),
            anisotropy=None if np.isnan(anisotropy) else float(anisotropy),
        )
        for i, (source, key, anisotropy) in enumerate(zip(sources, keys, anisotropies))
    ]


# arguments that `train` sets itself; the `*_files` ones would make cellpose write
# `*_flows.tif` files next to the inputs
_RESERVED_TRAIN_ARGS = (
    "train_data", "train_labels", "test_data", "test_labels",
    "train_files", "train_labels_files", "test_files", "test_labels_files", "load_files",
)


def _require_cellpose(what: str) -> None:
    """Fail clearly where cellpose and PyTorch are not installed (the pixi environment `data`)."""
    try:
        import cellpose  # noqa: F401
        import torch  # noqa: F401
    except ImportError as e:
        raise ImportError(
            f"{what} needs cellpose and PyTorch, which are not installed in this Python "
            f"environment ({e.name} is missing). The pixi environment 'data' only loads and "
            "prepares data; train and segment in the default one (`pixi run python ...`)."
        ) from e


def _cuda_device(gpu: int):
    """`torch.device("cuda:<gpu>")` for a zero-based card index, after checking the index."""
    import torch

    if isinstance(gpu, bool) or not isinstance(gpu, (int, np.integer)):
        raise TypeError(f"gpu must be a zero-based integer index of a CUDA card, got {gpu!r}")
    if not torch.cuda.is_available():
        raise ValueError(f"gpu={gpu} requested, but CUDA is not available to PyTorch here")
    count = torch.cuda.device_count()
    if not 0 <= gpu < count:
        cards = ", ".join(f"{i}: {torch.cuda.get_device_name(i)}" for i in range(count))
        raise ValueError(
            f"gpu={gpu} is out of range: {count} CUDA card(s) visible ({cards}); valid indices "
            f"are 0..{count - 1} (CUDA_VISIBLE_DEVICES, if set, renumbers the visible cards)"
        )
    return torch.device(f"cuda:{int(gpu)}")


def _to_gpu(model, gpu: int | None) -> None:
    """Move `model` (network and its recorded device) to CUDA card `gpu`; None leaves it as is."""
    if gpu is None:
        return
    device = _cuda_device(gpu)
    # where the weights really are (cellpose's `model.net.device` reads the same)
    current = next(model.net.parameters()).device
    if current == device and model.device == device:
        return  # already there
    if current != device:
        logger.info("moving the model from %s to %s", current, device)
        model.net.to(device)
    model.device = device  # used by cellpose's eval() for the post-processing
    model.gpu = True


class ModelError(ValueError):
    """A cellpose model that cannot be found or loaded."""


def _create_model(pretrained_model: str, gpu: int | None, what: str):
    _require_cellpose(f"Loading {what}")
    import torch
    from cellpose import models

    device = torch.device("cpu") if gpu is None else _cuda_device(gpu)
    try:
        model = models.CellposeModel(pretrained_model=pretrained_model, device=device)
    except Exception as e:
        raise ModelError(f"Cannot load {what}: {e!r}") from e
    logger.info("loaded %s on %s", what, model.device)
    return model


def load_model(path: str | Path, gpu: int | None = 0):
    """Load a cellpose model from a model file, e.g. one saved by `train()`.

    `path`: the model file itself (`train()` saves to `<save_path>/models/<model_name>`).
    `gpu`: zero-based index of the CUDA card to load the model onto; None for the CPU.
    Returns a `cellpose.models.CellposeModel` for `train()` and `segment()`.

    Unlike cellpose, which silently falls back to its default model when the path does not
    exist, this raises `ModelError`.
    """
    path = Path(path).expanduser()
    if not path.exists():
        hint = ""
        if path.parent.is_dir():
            found = sorted(p.name for p in path.parent.iterdir() if p.is_file())
            hint = f"; files in {path.parent}: {_listing(found) or 'none'}"
        raise ModelError(f"The model file {path} does not exist{hint}")
    if path.is_dir():
        found = sorted(str(p.relative_to(path)) for p in path.glob("*") if p.is_file())
        found += sorted(str(p.relative_to(path)) for p in path.glob("models/*") if p.is_file())
        raise ModelError(
            f"{path} is a folder, give the model file itself; files in it: "
            f"{_listing(found) or 'none'}"
        )
    return _create_model(str(path.resolve()), gpu, f"the cellpose model {path}")


def builtin_model_names() -> list[str]:
    """Names of the official cellpose models that `load_builtin_model()` accepts."""
    _require_cellpose("builtin_model_names()")
    from cellpose import models

    return list(models.MODEL_NAMES)


def load_builtin_model(name: str = "cpsam_v2", gpu: int | None = 0):
    """Load an official cellpose model by name (see `builtin_model_names()`).

    The weights are downloaded into cellpose's model folder on first use (`~/.cellpose/models`,
    or `$CELLPOSE_LOCAL_MODELS_PATH`). `gpu`: zero-based index of the CUDA card to load the
    model onto; None for the CPU. Returns a `cellpose.models.CellposeModel` for `train()` and
    `segment()`; training starts from these weights and saves a new model file.
    """
    names = builtin_model_names()
    if name not in names:
        raise ModelError(
            f"{name!r} is not an official cellpose model; available: {', '.join(names)} "
            "(use load_model() for a model file)"
        )
    return _create_model(name, gpu, f"the official cellpose model {name!r}")


def train(
    model,
    train_items: Sequence[TrainItem],
    test_items: Sequence[TrainItem] | None = None,
    *,
    gpu: int | None = None,
    **train_seg_kwargs: Any,
):
    """Train `model` (a `cellpose.models.CellposeModel`) on the items.

    Images are normalized by cellpose's default normalization; pass `normalize` (bool or dict,
    as cellpose's `train_seg` takes it) to change that, and use the same at inference.
    `gpu`: zero-based index of the CUDA card to train on; the model is moved there (and stays
    there afterwards). None keeps the device the model was created on.
    Other keyword arguments go to `cellpose.train.train_seg` (n_epochs, learning_rate,
    batch_size, save_path, model_name, ...). Returns what `train_seg` returns:
    (model file path, train losses, test losses).
    On a CUDA card, the peak GPU memory PyTorch used during training is logged at INFO level
    when training ends, also when it fails (e.g. running out of GPU memory).
    """
    _require_cellpose("train()")
    from cellpose import train as cp_train

    reserved = sorted(set(train_seg_kwargs) & set(_RESERVED_TRAIN_ARGS))
    if reserved:
        raise TypeError(f"train() sets these arguments itself, do not pass them: {reserved}")
    _to_gpu(model, gpu)

    if train_seg_kwargs.get("save_path") is not None:  # cellpose only creates `<save_path>/models`
        Path(train_seg_kwargs["save_path"]).mkdir(parents=True, exist_ok=True)

    train_data, train_labels = materialize(train_items, what="training data")
    test_data, test_labels = materialize(test_items, what="test data") if test_items else (None, None)
    for role, items, data in (("training", train_items, train_data), ("test", test_items, test_data)):
        volumes = [item.source for item, image in zip(items or (), data or ()) if image.ndim != 2]
        if volumes:
            raise DataError(
                f"cellpose trains on 2D images only, but {len(volumes)} {role} item(s) are 3D; "
                f"break them into 2D planes before training, e.g. with xy_planes() or "
                f"ortho_planes(): "
                f"{_listing(volumes)}"
            )
    with _gpu_peak_memory(next(model.net.parameters()).device):
        return cp_train.train_seg(
            model.net,
            train_data=train_data,
            train_labels=train_labels,
            test_data=test_data,
            test_labels=test_labels,
            min_train_masks=1,
            **train_seg_kwargs,
        )


@contextlib.contextmanager
def _gpu_peak_memory(device):
    """Log the peak GPU memory PyTorch used on `device` within the block, also when it fails
    (e.g. out of memory); does nothing for a non-CUDA device."""
    if device.type != "cuda":
        yield
        return
    import torch

    torch.cuda.reset_peak_memory_stats(device)  # the peak starts from what is allocated now
    outcome = "failed"
    try:
        yield
        outcome = "done"
    finally:
        props = torch.cuda.get_device_properties(device)
        logger.info(
            "training %s, GPU %s (%s): peak %.1f MiB allocated by tensors, %.1f MiB reserved by "
            "PyTorch, of %.1f MiB on the card",
            outcome, device, props.name,
            torch.cuda.max_memory_allocated(device) / _MiB,
            torch.cuda.max_memory_reserved(device) / _MiB,
            props.total_memory / _MiB,
        )


def segment(
    model,
    image: np.ndarray,
    *,
    gpu: int | None = None,
    **eval_kwargs: Any,
) -> np.ndarray:
    """Segment one 2D (Y, X) or 3D (Z, Y, X) raw image; returns the instance mask (same shape).

    `normalize=True` is passed to cellpose explicitly (must be reset since cellpose keeps the last
    value it was given in a module-wide default); it should match what the model was trained with.
    A 3D image is segmented with `z_axis=0` and, unless given otherwise, `do_3D=True` (cellpose runs
    the 2D model on the YX, ZY and ZX planes and combines the flows; pass `anisotropy` for unequal
    voxel sizes, e.g. `anisotropy=item.anisotropy` of the item the image comes from, or
    `do_3D=False, stitch_threshold=...` to stitch per-plane 2D masks instead).
    `gpu`: zero-based index of the CUDA card to run on; the model is moved there (and stays
    there afterwards). None keeps the device the model is on.
    """
    _require_cellpose("segment()")
    _to_gpu(model, gpu)
    image = np.asarray(image) # materializes (in the RAM) the image
    validate(image, np.zeros(image.shape, np.uint8), "image to segment")
    if image.ndim == 3:
        eval_kwargs.setdefault("z_axis", 0)
        eval_kwargs.setdefault("do_3D", True)
    masks, _flows, _styles = model.eval(image, normalize=True, **eval_kwargs)
    return masks

