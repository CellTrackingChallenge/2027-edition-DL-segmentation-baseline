"""Validate the converted container (.ozx archive or OME-Zarr directory) against
the source TIFFs: OME-Zarr 0.6 metadata of every image group together with its
labels group and label image (ngff-zarr's validator), RFC-9 archive layout, the
expected pyramids (levels, scales, translations, shapes, chunks, shards), and
that the full-resolution levels reproduce every raw and mask TIFF exactly."""

import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import ngff_zarr as nz
import tifffile

from convert import (CHUNK_2D, CHUNK_3D, LABEL_NAME, OME_VERSION, SCALES_FILE, calibration,
                     find_pairs, load_scales, num_levels)


def read_json(container: Path, key: str) -> dict:
    if container.is_dir():
        return json.loads((container / key).read_text())
    with zipfile.ZipFile(container) as zf:
        return json.loads(zf.read(key))


def check_archive(ozx: Path) -> list[str]:
    errors = []
    with zipfile.ZipFile(ozx) as zf:
        infos = zf.infolist()
        if infos[0].filename != "zarr.json":
            errors.append(f"first entry is {infos[0].filename}, not zarr.json")
        seen_data = False
        for i in infos:
            if i.compress_type != zipfile.ZIP_STORED:
                errors.append(f"{i.filename} is ZIP-compressed")
                break
            if i.filename.endswith("zarr.json"):
                if seen_data:
                    errors.append(f"{i.filename} after data entries (jsonFirst)")
                    break
            else:
                seen_data = True
        comment = json.loads(zf.comment or b"{}")
        if comment.get("ome", {}).get("version") != OME_VERSION:
            errors.append(f"ZIP comment lacks ome.version {OME_VERSION}: {comment}")
    return errors


def check_pyramid(container: Path, path: str, files: list[Path], levels: int, every: int,
                  scale: dict, units: dict) -> list[str]:
    """Levels, shapes, transforms (from the full-resolution `scale`), axis `units`,
    chunks and shards of the image at `path`, and its full resolution against
    the source `files`."""
    errors = []
    ms = nz.from_ngff_zarr(f"{container}/{path}")
    first = tifffile.imread(files[0])
    c = CHUNK_3D if first.ndim == 3 else CHUNK_2D
    if len(ms.images) != levels:
        errors.append(f"{len(ms.images)} levels, expected {levels}")
    dims = list(ms.images[0].dims)
    axes = {a.name: a.unit for a in ms.metadata.coordinateSystems[0].axes}
    if axes != {d: units[d] for d in dims}:
        errors.append(f"axis units {axes}, expected {units}")

    for k, (img, ds) in enumerate(zip(ms.images, ms.metadata.datasets)):
        f = 2**k
        exp_shape = (len(files), *first.shape[:-2], first.shape[-2] // f, first.shape[-1] // f)
        if img.data.shape != exp_shape:
            errors.append(f"level {k}: shape {img.data.shape}, expected {exp_shape}")
        tr = {t.type: t for t in ds.coordinateTransformations[0].transformations}
        xy = lambda d: f if d in ("y", "x") else 1
        exp_scale = [scale[d] * xy(d) for d in dims]
        exp_trans = [(xy(d) - 1) / 2 * scale[d] for d in dims]
        if not (np.allclose(tr["scale"].scale, exp_scale)
                and np.allclose(tr["translation"].translation, exp_trans)):
            errors.append(f"level {k}: scale/translation {tr['scale'].scale}/{tr['translation'].translation}, "
                          f"expected {exp_scale}/{exp_trans}")
        arr_meta = read_json(container, f"{path}/{ds.path}/zarr.json")
        codec = arr_meta["codecs"][0]
        shard = arr_meta["chunk_grid"]["configuration"]["chunk_shape"]
        inner = codec["configuration"]["chunk_shape"]
        exp_inner = [1] + [min(c, s) for s in exp_shape[1:]]
        if codec["name"] != "sharding_indexed" or inner != exp_inner:
            errors.append(f"level {k}: inner chunks {inner}, expected {exp_inner}")
        if shard[0] != 1 or any(s < e for s, e in zip(shard[1:], exp_shape[1:])):
            errors.append(f"level {k}: shard {shard} is not one whole time point")

    full = ms.images[0].data
    for t in range(0, len(files), every):
        if not np.array_equal(full[t].compute(), tifffile.imread(files[t])):
            errors.append(f"level 0, t={t}: differs from {files[t]}")
            break
    return errors


def check_group(container: Path, prefix: str, raw_files: list[Path], mask_files: list[Path], every: int,
                scales: dict) -> list[str]:
    errors = []
    try:  # image + its labels group + the label images it lists
        nz.from_ngff_zarr(f"{container}/{prefix}", validate=True)
    except Exception as e:
        errors.append(f"metadata: {e}")
    labels = read_json(container, f"{prefix}/labels/zarr.json")["attributes"]["ome"]
    if labels.get("labels") != [LABEL_NAME]:
        errors.append(f"labels group lists {labels.get('labels')}, expected [{LABEL_NAME!r}]")
    label_ome = read_json(container, f"{prefix}/labels/{LABEL_NAME}/zarr.json")["attributes"]["ome"]
    if "image-label" not in label_ome:
        errors.append("label image has no image-label metadata")
    if "consolidated_metadata" not in read_json(container, f"{prefix}/zarr.json"):
        errors.append("image group has no consolidated metadata")

    levels = num_levels(prefix)
    scale, units = calibration(prefix, scales, tifffile.imread(raw_files[0]).ndim + 1)
    errors += [f"raw {e}" for e in check_pyramid(
        container, prefix, raw_files, levels, every, scale, units)]
    errors += [f"masks {e}" for e in check_pyramid(
        container, f"{prefix}/labels/{LABEL_NAME}", mask_files, levels, every, scale, units)]
    return errors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw_dir", type=Path)
    ap.add_argument("masks_dir", type=Path)
    ap.add_argument("container", type=Path, help=".ozx archive or OME-Zarr directory")
    ap.add_argument("--only", nargs="+", metavar="PREFIX")
    ap.add_argument("--every", type=int, default=1, help="compare every n-th time point (default: all)")
    ap.add_argument("--scales", type=Path, default=SCALES_FILE)
    args = ap.parse_args()
    scales = load_scales(args.scales)

    pairs = find_pairs(args.raw_dir, args.masks_dir)
    if args.only:
        pairs = {p: pairs[p] for p in args.only}

    failed = 0
    if args.container.is_file():
        errs = check_archive(args.container)
        print(f"archive layout: {'OK' if not errs else errs}")
        failed += bool(errs)
    for prefix, (raw_files, mask_files) in pairs.items():
        errs = check_group(args.container, prefix, raw_files, mask_files, args.every, scales)
        print(f"{prefix}: {'OK' if not errs else 'FAILED'}", flush=True)
        for e in errs:
            print("   ", e)
        failed += bool(errs)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
