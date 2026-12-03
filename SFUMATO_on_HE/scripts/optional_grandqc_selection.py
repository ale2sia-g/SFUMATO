#!/usr/bin/env python
"""Optional - regenerate the tissue-based tile selection with GrandQC and compare it with the reference list.

    python scripts/optional_grandqc_selection.py --config configs/he_breast.json

Run after steps 00 and 03 (needs the OpenSlide copy of the slide and the transcript rectangle).
GPU environment (TRIDENT, GrandQC weights downloaded by TRIDENT).
  1. GrandQC tissue segmentation with TRIDENT (model's own resolution, holes_are_tissue=True).
  2. Tile grid with TRIDENT's WSIPatcher: 256 px at 0.5 um/px (352 level-0 px), overlap 128 px
     (step 176 level-0 px); every tile touching the tissue polygons (threshold 0).
  3. Selection: central 128 px of the tile >= 50% inside the union of the tissue polygons and
     >= 50% inside the transcript rectangle.
  4. Comparison of the selected (row, col) with reference/selected_tiles_grid.csv: tiles only in the
     regenerated selection, tiles only in the reference, and whether the order is the same.
The reference list is never changed and the downstream steps always use it.
Outputs in outputs/optional_grandqc/: tissue polygons, grandqc_selected_tiles_grid.csv, comparison.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfumato_he.config import load_config, out_dir  # noqa: E402
from sfumato_he import extraction as ex  # noqa: E402
from sfumato_he import geometry as g  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    t, s, grid = cfg["tiling"], cfg["selection"], cfg["grid"]
    mpp = float(cfg["slide"]["mpp_um"])
    out = out_dir(cfg, "optional_grandqc")
    rect = json.loads((Path(cfg["paths"]["outputs_dir"]) / "03_selection" / "transcript_rectangle.json")
                      .read_text())["rectangle_xmin_ymin_xmax_ymax"]

    from trident import load_wsi
    from trident.segmentation_models import segmentation_model_factory

    wsi = load_wsi(str(cfg["paths"]["slide_openslide_tiff"]), mpp=mpp, lazy_init=False)
    model = segmentation_model_factory(t["tissue_segmenter"])
    geojson = wsi.segment_tissue(model, target_mag=model.target_mag, job_dir=str(out / "tissue"),
                                 device=t["device"], holes_are_tissue=t["holes_are_tissue"])
    coords, info = ex.tile_grid(wsi, wsi.gdf_contours, t["tile_px"], t["mpp_um"], t["overlap_px"], mpp,
                                t["touch_threshold"])
    size, step = info["patch_size_native"], info["step_native"]
    if size != grid["tile_native_px"] or step != grid["step_native_px"]:
        raise SystemExit(f"grid differs from the configuration: tile {size}, step {step}")
    print(f"GrandQC: {len(coords)} tiles touching tissue", flush=True)

    tissue = shapely.union_all(g.load_tissue_polygons(geojson))
    tissue_frac = g.fraction_inside(g.tile_boxes(coords, size, s["centre_fraction"]), tissue)
    rect_frac = g.fraction_inside(g.tiles_in_xenium_px(coords, size, cfg["xenium"]["he_to_xenium_affine"],
                                                       s["centre_fraction"]), shapely.box(*rect))
    keep = (tissue_frac >= s["min_centre_in_tissue"]) & (rect_frac >= s["min_centre_in_transcript_rectangle"])
    sel = coords[keep]
    new = pd.DataFrame({"row": (sel[:, 1] - grid["origin_native_px"][1]) // step,
                        "col": (sel[:, 0] - grid["origin_native_px"][0]) // step})
    new.to_csv(out / "grandqc_selected_tiles_grid.csv", index=False)

    ref = pd.read_csv(cfg["paths"]["reference_tiles"])
    a = set(map(tuple, new[["row", "col"]].values))
    b = set(map(tuple, ref[["row", "col"]].values))
    only_new, only_ref = sorted(a - b), sorted(b - a)
    same_order = len(new) == len(ref) and np.array_equal(new.values, ref[["row", "col"]].values)
    report = {"n_regenerated": len(new), "n_reference": len(ref), "identical_set": not only_new and not only_ref,
              "identical_order": bool(same_order), "only_in_regenerated": [list(map(int, x)) for x in only_new],
              "only_in_reference": [list(map(int, x)) for x in only_ref], "tissue_geojson": str(geojson)}
    (out / "comparison.json").write_text(json.dumps(report, indent=2))
    print(f"regenerated {len(new)} vs reference {len(ref)} tiles: {len(only_new)} only regenerated, "
          f"{len(only_ref)} only reference, same order {same_order} -> {out / 'comparison.json'}")


if __name__ == "__main__":
    main()
