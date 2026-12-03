#!/usr/bin/env python
"""Step 01 - tiles of the published analysis from the reference list (no GPU, no tissue segmentation).

    python scripts/01_reference_tiles.py --config configs/he_breast.json

reference/selected_tiles_grid.csv lists the 9,846 selected tiles as (row, col) on the regular tile grid
of the H&E level-0 image: top-left (x, y) = (col, row) * step, with step = 176 level-0 px
(= 128 px at 0.5 um/px) and tile side 352 level-0 px (= 256 px at 0.5 um/px), origin (0, 0).
The order of the rows is the order used in the published run (row, then column) and is kept: the SVD and
the BGM initialisation depend on the order of the data.
Output: outputs/01_tiles/tiles_coords.h5 (dataset `coords`, N x 2, with attributes patch_size_native,
step_native).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfumato_he.config import load_config, out_dir  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    grid = cfg["grid"]
    ref = pd.read_csv(cfg["paths"]["reference_tiles"])
    if ref.duplicated().any():
        raise SystemExit("duplicated tiles in the reference list")
    if (ref["row"] < 0).any() or (ref["col"] < 0).any() or (ref["row"] >= grid["rows"]).any() \
            or (ref["col"] >= grid["cols"]).any():
        raise SystemExit("reference tiles outside the grid")
    step, size = int(grid["step_native_px"]), int(grid["tile_native_px"])
    coords = np.column_stack([grid["origin_native_px"][0] + ref["col"].values * step,
                              grid["origin_native_px"][1] + ref["row"].values * step]).astype(np.int64)
    out = out_dir(cfg, "01_tiles")
    with h5py.File(out / "tiles_coords.h5", "w") as f:
        d = f.create_dataset("coords", data=coords)
        d.attrs["patch_size_native"] = size
        d.attrs["step_native"] = step
        d.attrs["source"] = "reference/selected_tiles_grid.csv"
    print(f"{len(coords)} reference tiles ({size} level-0 px, step {step}) -> {out / 'tiles_coords.h5'}")


if __name__ == "__main__":
    main()
