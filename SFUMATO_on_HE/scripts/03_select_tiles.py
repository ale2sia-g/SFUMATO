#!/usr/bin/env python
"""Step 03 - transcript rectangle and table of the selected tiles (CPU environment).

    python scripts/03_select_tiles.py --config configs/he_breast.json

Transcript rectangle (evaluation region of steps 06-07): bounding box in Xenium px of all transcripts of
the 10x transcripts.csv.gz, control features (NegControl, BLANK) removed, um -> px with 0.2125 um/px,
extremes taken on float32 values, negative minima clipped to 0.

The selected tiles are the reference tiles of step 01 (published selection: central 128 px of the tile
>= 50% inside the GrandQC tissue polygons and >= 50% inside the transcript rectangle). This step
recomputes the rectangle criterion for every reference tile and REPORTS tiles that do not satisfy it;
it never adds or removes tiles. The tissue criterion can be re-checked with
scripts/optional_grandqc_selection.py.

Input: outputs/01_tiles/tiles_coords.h5 (or --tiles-h5). Outputs in outputs/03_selection/:
selected_tiles.csv (tile = row of the reference list, row, col, x, y, centres in H&E and Xenium px,
xenium_frac_centre), transcript_rectangle.json, tile_geometry.json, check_rectangle.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import pandas as pd
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfumato_he.config import load_config, out_dir  # noqa: E402
from sfumato_he import geometry as g  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--tiles-h5", default=None, help="default: outputs/01_tiles/tiles_coords.h5")
    args = ap.parse_args()
    cfg = load_config(args.config)
    s, xen, grid = cfg["selection"], cfg["xenium"], cfg["grid"]
    tiles_h5 = Path(args.tiles_h5) if args.tiles_h5 else Path(cfg["paths"]["outputs_dir"]) / "01_tiles" / "tiles_coords.h5"
    out = out_dir(cfg, "03_selection")

    extent = g.transcript_extent(cfg["paths"]["transcripts_csv_gz"], xen["um_per_px"], xen["control_pattern"])
    rect = g.transcript_rectangle(extent)
    (out / "transcript_rectangle.json").write_text(json.dumps(
        {"transcript_extent_xmin_xmax_ymin_ymax": extent, "rectangle_xmin_ymin_xmax_ymax": rect}, indent=2))
    print(f"transcript rectangle (Xenium px): {rect}", flush=True)

    with h5py.File(tiles_h5, "r") as f:
        coords = f["coords"][:]
        size = int(f["coords"].attrs["patch_size_native"])
        step = int(f["coords"].attrs["step_native"])
    (out / "tile_geometry.json").write_text(json.dumps({"patch_size_native": size, "step_native": step}, indent=2))
    affine = xen["he_to_xenium_affine"]
    df = pd.DataFrame({"tile": range(len(coords)),
                       "row": (coords[:, 1] - grid["origin_native_px"][1]) // step,
                       "col": (coords[:, 0] - grid["origin_native_px"][0]) // step,
                       "x": coords[:, 0], "y": coords[:, 1]})
    df["xenium_frac_centre"] = g.fraction_inside(
        g.tiles_in_xenium_px(coords, size, affine, s["centre_fraction"]), shapely.box(*rect))
    centre_he = coords + size / 2.0
    centre_xen = g.apply_affine(affine, centre_he)
    df["centre_x_he"], df["centre_y_he"] = centre_he[:, 0], centre_he[:, 1]
    df["centre_x_xenium"], df["centre_y_xenium"] = centre_xen[:, 0], centre_xen[:, 1]
    df.to_csv(out / "selected_tiles.csv", index=False)

    fail = df[df["xenium_frac_centre"] < s["min_centre_in_transcript_rectangle"]]
    (out / "check_rectangle.json").write_text(json.dumps(
        {"n_tiles": int(len(df)), "n_not_satisfying_rectangle_criterion": int(len(fail)),
         "tiles_not_satisfying": fail[["tile", "row", "col", "xenium_frac_centre"]].to_dict("records")}, indent=2))
    print(f"{len(df)} tiles -> {out / 'selected_tiles.csv'}; "
          f"{len(fail)} do not satisfy the rectangle criterion (reported in check_rectangle.json)")


if __name__ == "__main__":
    main()
