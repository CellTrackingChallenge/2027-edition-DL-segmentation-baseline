"""Write the TIFF metadata CSV that `cellpose_data.tiff_items()` reads, for raw/mask TIFF
pairs named as for `convert.py`: raw/<prefix>_t<NNNN>.tif and masks/<prefix>_mask<NNNN>.tif.

One line per pair, with the image size taken from the TIFF headers (no pixels are read) and
the voxel size from scales.yaml (`pixel_scale` of the prefix, [z,] y, x in array order):

  image : mask : size_xyz_voxels : voxel_size_xyz_um
  Fluo-N3DH-CHO_01_t0000.tif : Fluo-N3DH-CHO_01_mask0000.tif : 512x443x5 : 0.202x0.202x1
  DIC-C2DH-HeLa_01_t0000.tif : DIC-C2DH-HeLa_01_mask0000.tif : 512x512 : 0.19x0.19

Sizes and voxel sizes are listed along X, Y (and Z for 3D), joined by `x`. The pixel unit of
every prefix must be micrometers. Every problem found (unpaired files, missing scales entries,
shape mismatches) is reported and nothing is written.
"""

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import tifffile
import yaml

RAW_RE = re.compile(r"^(?P<prefix>.+)_t(?P<index>\d+)\.tif$")
MASK_RE = re.compile(r"^(?P<prefix>.+)_mask(?P<index>\d+)\.tif$")
SCALES_FILE = Path(__file__).with_name("scales.yaml")
MICROMETERS = {"microns", "micron", "micrometer", "micrometers", "um", "µm"}
HEADER = "image : mask : size_xyz_voxels : voxel_size_xyz_um"


def find_files(folder: Path, name_re: re.Pattern) -> dict[tuple[str, int], Path]:
    """(prefix, index) -> file."""
    if not folder.is_dir():
        sys.exit(f"{folder} is not a folder")
    return {
        (m["prefix"], int(m["index"])): f
        for f in sorted(folder.iterdir())
        if (m := name_re.match(f.name))
    }


def tiff_shape(f: Path) -> tuple[int, ...]:
    with tifffile.TiffFile(f) as tif:
        return tuple(tif.series[0].shape)


def xyz(values) -> str:
    """Values in array order ([z,] y, x) -> 'XxY[xZ]'."""
    return "x".join(f"{v:g}" for v in reversed(values))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw_dir", type=Path)
    ap.add_argument("masks_dir", type=Path)
    ap.add_argument("out", type=Path, help="the CSV file to write (e.g. metadata.csv)")
    ap.add_argument("--scales", type=Path, default=SCALES_FILE,
                    help=f"per-prefix calibration (default: {SCALES_FILE.name} next to this script)")
    args = ap.parse_args()

    raw, masks = find_files(args.raw_dir, RAW_RE), find_files(args.masks_dir, MASK_RE)
    with open(args.scales) as f:
        scales = yaml.safe_load(f)

    problems: list[str] = []
    only_masks = sorted(masks.keys() - raw.keys())
    if only_masks:
        problems.append(f"{len(only_masks)} mask(s) without a raw image, e.g. {masks[only_masks[0]].name}")
    pairs = sorted(masks.keys() & raw.keys())
    if not pairs:
        problems.append(f"no raw/mask pairs found in {args.raw_dir} and {args.masks_dir}")
    print(f"{len(pairs)} pair(s), {len(raw) - len(pairs)} raw image(s) without a mask (skipped)", flush=True)

    by_prefix: dict[str, list[int]] = defaultdict(list)
    for prefix, index in pairs:
        by_prefix[prefix].append(index)

    lines = [HEADER]
    for n, (prefix, indices) in enumerate(sorted(by_prefix.items()), 1):
        print(f"[{n}/{len(by_prefix)}] {prefix}: {len(indices)} pair(s)", flush=True)
        entry = scales.get(prefix) if isinstance(scales, dict) else None
        if entry is None:
            problems.append(f"{prefix}: no entry in {args.scales}")
            continue
        unit = str(entry.get("pixel_unit", "")).strip()
        if unit not in MICROMETERS:
            problems.append(f"{prefix}: pixel_unit {unit!r} in {args.scales} is not micrometers")
            continue
        pixel_scale = [float(v) for v in entry["pixel_scale"]]
        for index in indices:
            raw_file, mask_file = raw[prefix, index], masks[prefix, index]
            shape, mask_shape = tiff_shape(raw_file), tiff_shape(mask_file)
            if shape != mask_shape:
                problems.append(f"{raw_file.name} has shape {shape} but {mask_file.name} {mask_shape}")
            elif len(shape) != len(pixel_scale):
                problems.append(f"{raw_file.name} has shape {shape}, but the pixel_scale of {prefix} "
                                f"is {pixel_scale}")
            else:
                lines.append(f"{raw_file.name} : {mask_file.name} : {xyz(shape)} : {xyz(pixel_scale)}")

    if problems:
        shown = problems[:20] + ([f"... ({len(problems)} problems in total)"] if len(problems) > 20 else [])
        sys.exit("Nothing written:\n  " + "\n  ".join(shown))
    args.out.write_text("\n".join(lines) + "\n")
    print(f"{len(lines) - 1} line(s) written to {args.out}")


if __name__ == "__main__":
    main()
