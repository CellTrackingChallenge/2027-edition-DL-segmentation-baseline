"""Pack an OME-Zarr directory store into an RFC-9 zipped OME-Zarr (.ozx):
entries stored uncompressed, zarr.json files first (root first), OME ZIP comment."""

import argparse
import json
from pathlib import Path

from ngff_zarr import write_store_to_zip

from convert import OME_VERSION


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("store", type=Path, help="OME-Zarr directory (e.g. masks.ome.zarr)")
    ap.add_argument("ozx", type=Path, help="output archive (e.g. masks.ozx)")
    args = ap.parse_args()

    if not (args.store / "zarr.json").is_file():
        raise SystemExit(f"{args.store} has no root zarr.json")
    write_store_to_zip(args.store, args.ozx, version=OME_VERSION)

    import zipfile

    with zipfile.ZipFile(args.ozx) as zf:
        names = zf.namelist()
        print(f"{args.ozx}: {len(names)} entries, {args.ozx.stat().st_size / 2**20:.1f} MiB")
        print("first entry:", names[0], "| comment:", json.loads(zf.comment))


if __name__ == "__main__":
    main()
