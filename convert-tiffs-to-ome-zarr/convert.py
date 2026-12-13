"""Convert pairs of raw images and their segmentation masks into one OME-Zarr 0.6
directory store. Files are grouped by prefix: raw/<prefix>_t<NNNN>.tif and
masks/<prefix>_mask<NNNN>.tif; the raw and mask files with the same prefix and
time index NNNN form a pair.

Layout (flat, one image per prefix):
  zarr.json                       plain Zarr v3 root group
  <prefix>/                       raw data, multiscale image
  <prefix>/labels/                labels group, "labels": ["masks"]
  <prefix>/labels/masks/          masks, multiscale label image ("image-label")

- axes: t,y,x (2D) or t,z,y,x (3D); at full resolution the scales come from
  scales.yaml (per prefix: pixel_scale [z,]y,x with pixel_unit, time_scale with
  time_unit) and the translations are 0.0
- pyramid: XY only (no z), 3 levels (4 for BF-C2DL-HSC); raw by binning (block mean),
  masks by mode (label-safe binning); the coarser levels carry the binning
  translations ngff-zarr derives ((level pixel size - full-res pixel size) / 2)
- chunks: 128x128 (2D) / 32x32x32 (3D), one time point per shard
"""

import argparse
import json
import math
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import dask
import dask.array as da
import ngff_zarr as nz
import tifffile
import yaml
from ngff_zarr._zarrista_utils import consolidate_metadata

OME_VERSION = "0.6"
LABEL_NAME = "masks"
RAW_RE = re.compile(r"^(?P<prefix>.+)_t(?P<index>\d+)\.tif$")
MASK_RE = re.compile(r"^(?P<prefix>.+)_mask(?P<index>\d+)\.tif$")
CHUNK_2D = 128
CHUNK_3D = 32
RAW_METHOD = nz.Methods.DASK_BIN_SHRINK
SCALES_FILE = Path(__file__).with_name("scales.yaml")
# unit spellings found in scales.yaml -> the UDUNITS-2 names OME-Zarr requires
UNIT_NAMES = {
    "microns": "micrometer", "micron": "micrometer", "um": "micrometer", "µm": "micrometer",
    "nm": "nanometer", "mm": "millimeter",
    "min": "minute", "mins": "minute", "minutes": "minute",
    "s": "second", "sec": "second", "seconds": "second", "ms": "millisecond",
    "h": "hour", "hours": "hour",
}
LABEL_METHOD = nz.Methods.DASK_IMAGE_MODE


def find_groups(folder: Path, name_re: re.Pattern) -> dict[str, list[Path]]:
    """prefix -> files sorted by time index (checked contiguous from 0)."""
    groups: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for f in folder.iterdir():
        m = name_re.match(f.name)
        if m:
            groups[m["prefix"]].append((int(m["index"]), f))
    result = {}
    for prefix, items in sorted(groups.items()):
        items.sort()
        if [i for i, _ in items] != list(range(len(items))):
            sys.exit(f"{folder}/{prefix}: time indices are not contiguous from 0")
        result[prefix] = [f for _, f in items]
    return result


def find_pairs(raw_dir: Path, masks_dir: Path) -> dict[str, tuple[list[Path], list[Path]]]:
    """prefix -> (raw files, mask files); both folders must hold the same prefixes,
    each with the same number of time points (indices are contiguous from 0)."""
    raw, masks = find_groups(raw_dir, RAW_RE), find_groups(masks_dir, MASK_RE)
    if raw.keys() != masks.keys():
        sys.exit(f"groups differ: only raw {sorted(raw.keys() - masks.keys())}, "
                 f"only masks {sorted(masks.keys() - raw.keys())}")
    for p in raw:
        if len(raw[p]) != len(masks[p]):
            sys.exit(f"{p}: {len(raw[p])} raw but {len(masks[p])} mask time points")
    return {p: (raw[p], masks[p]) for p in raw}


def load_scales(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def calibration(prefix: str, scales: dict, ndim: int) -> tuple[dict, dict]:
    """Full-resolution scale and unit per axis of a (t, [z,] y, x) array of
    `ndim` dimensions, from the `prefix` entry of scales.yaml."""
    if prefix not in scales:
        sys.exit(f"{prefix}: no entry in the scales file")
    entry = scales[prefix]
    spatial = ["z", "y", "x"][4 - ndim:]
    pixel_scale = [float(v) for v in entry["pixel_scale"]]
    if len(pixel_scale) != len(spatial):
        sys.exit(f"{prefix}: pixel_scale {pixel_scale} does not fit the axes {spatial}")
    unit = lambda u: UNIT_NAMES.get(str(u).strip(), str(u).strip())
    scale = {"t": float(entry["time_scale"])} | dict(zip(spatial, pixel_scale))
    units = {"t": unit(entry["time_unit"])} | {d: unit(entry["pixel_unit"]) for d in spatial}
    return scale, units


def num_levels(prefix: str) -> int:
    return 4 if prefix.startswith("BF-C2DL-HSC") else 3


def frame_info(f: Path) -> tuple[tuple[int, ...], object]:
    with tifffile.TiffFile(f) as tif:
        s = tif.series[0]
        return s.shape, s.dtype


def lazy_stack(files: list[Path]) -> da.Array:
    """A (t, [z,] y, x) dask array reading one TIFF per time point."""
    shape, dtype = frame_info(files[0])
    for f in files:  # cheap header-only check that all frames agree
        if frame_info(f) != (shape, dtype):
            sys.exit(f"{f}: {frame_info(f)} differs from {(shape, dtype)}")
    read = dask.delayed(tifffile.imread, pure=True)
    frames = [da.from_delayed(read(f), shape=shape, dtype=dtype) for f in files]
    return da.stack(frames, axis=0)


def write_pyramid(data: da.Array, name: str, levels: int, method, store: Path,
                  scale: dict, units: dict) -> None:
    is3d = data.ndim == 4
    dims = ["t", "z", "y", "x"] if is3d else ["t", "y", "x"]
    c = CHUNK_3D if is3d else CHUNK_2D
    image = nz.to_ngff_image(
        data,
        dims=dims,
        scale=scale,
        translation={d: 0.0 for d in dims},
        name=name,
        axes_units=units,
    )
    # absolute XY factors per coarser level; z (kept explicitly at 1) and t untouched
    scale_factors = [
        {"y": 2**k, "x": 2**k} | ({"z": 1} if is3d else {}) for k in range(1, levels)
    ]
    chunks = {"t": 1, "y": c, "x": c} | ({"z": c} if is3d else {})
    multiscales = nz.to_multiscales(
        image, scale_factors=scale_factors, method=method, chunks=chunks, cache=False
    )
    # one shard = one whole time point (shards wider than a level are clamped)
    sizes = dict(zip(dims, data.shape))
    chunks_per_shard = {d: math.ceil(sizes[d] / chunks[d]) for d in dims if d != "t"}
    chunks_per_shard["t"] = 1
    nz.to_ngff_zarr(
        str(store),
        multiscales,
        version=OME_VERSION,
        chunks_per_shard=chunks_per_shard,
        overwrite=True,
        consolidate_metadata=False,  # consolidated once per prefix, after labels are in
    )


def update_json(path: Path, update) -> None:
    doc = json.loads(path.read_text())
    update(doc)
    path.write_text(json.dumps(doc, indent=2))


def convert_group(prefix: str, raw_files: list[Path], mask_files: list[Path], out_root: Path,
                  scales: dict) -> None:
    raw, masks = lazy_stack(raw_files), lazy_stack(mask_files)
    if raw.shape != masks.shape:
        sys.exit(f"{prefix}: raw {raw.shape} and masks {masks.shape} differ in shape")
    scale, units = calibration(prefix, scales, raw.ndim)
    levels = num_levels(prefix)
    group = out_root / prefix
    if group.exists():
        shutil.rmtree(group)

    write_pyramid(raw, prefix, levels, RAW_METHOD, group, scale, units)

    labels = group / "labels"
    write_pyramid(masks, LABEL_NAME, levels, LABEL_METHOD, labels / LABEL_NAME, scale, units)
    (labels / "zarr.json").write_text(json.dumps({
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {"ome": {"version": OME_VERSION, "labels": [LABEL_NAME]}},
    }, indent=2))
    update_json(
        labels / LABEL_NAME / "zarr.json",
        lambda d: d["attributes"]["ome"].update({"image-label": {"source": {"image": "../../"}}}),
    )
    consolidate_metadata(str(group), 3)


def is_complete(group: Path) -> bool:
    """Consolidation is the last step of convert_group."""
    try:
        return "consolidated_metadata" in json.loads((group / "zarr.json").read_text())
    except FileNotFoundError:
        return False


def write_root(out_root: Path) -> None:
    """Plain Zarr v3 root group holding the per-prefix images."""
    (out_root / "zarr.json").write_text(
        json.dumps({"zarr_format": 3, "node_type": "group", "attributes": {}}, indent=2)
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw_dir", type=Path)
    ap.add_argument("masks_dir", type=Path)
    ap.add_argument("out", type=Path, help="output OME-Zarr directory (e.g. data.ome.zarr)")
    ap.add_argument("--only", nargs="+", metavar="PREFIX", help="convert only these groups")
    ap.add_argument("--skip-existing", action="store_true", help="skip groups already written")
    ap.add_argument("--scales", type=Path, default=SCALES_FILE,
                    help=f"per-prefix calibration (default: {SCALES_FILE.name} next to this script)")
    args = ap.parse_args()

    pairs = find_pairs(args.raw_dir, args.masks_dir)
    if args.only:
        unknown = set(args.only) - pairs.keys()
        if unknown:
            sys.exit(f"unknown prefixes: {sorted(unknown)}")
        pairs = {p: pairs[p] for p in args.only}
    scales = load_scales(args.scales)
    missing = sorted(pairs.keys() - scales.keys())
    if missing:  # fail before any writing, not halfway through
        sys.exit(f"no entry in {args.scales} for: {missing}")

    args.out.mkdir(parents=True, exist_ok=True)
    write_root(args.out)
    for n, (prefix, (raw_files, mask_files)) in enumerate(pairs.items(), 1):
        if args.skip_existing and is_complete(args.out / prefix):
            print(f"[{n}/{len(pairs)}] {prefix}: exists, skipped", flush=True)
            continue
        t0 = time.time()
        print(f"[{n}/{len(pairs)}] {prefix}: {len(raw_files)} frames ...", end=" ", flush=True)
        convert_group(prefix, raw_files, mask_files, args.out, scales)
        print(f"{time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
