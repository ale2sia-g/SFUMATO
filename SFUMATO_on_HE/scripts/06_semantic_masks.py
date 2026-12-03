#!/usr/bin/env python
"""Step 06 - H&E semantic masks (Invasive, DCIS) in Xenium pixels (CPU, ~32 GB RAM).

    python scripts/06_semantic_masks.py --config configs/he_breast.json --encoder gigapath
    python scripts/06_semantic_masks.py --config configs/he_breast.json --encoder uni2h

For each compartment, with the published cluster group of the encoder (configs/he_breast.json,
1-based IDs):
  1. sum of the aggregated posteriors of the group's clusters on the centre subtiles (step 05), 0 elsewhere;
  2. projection onto the full Xenium image (35416 x 25778 px): every Xenium pixel takes the value of the
     subtile it falls in (inverse affine, nearest subtile); no smoothing;
  3. SFUMATO's reconstruction_mask with thresholds 0.10 / 0.30 relative to the map maximum, then
     clean_binary_mask with min object (3 b)^2 and max hole (4 b)^2 px, b = masks.reference_scale_px
     (both functions from SFUMATO/make_masks/make_sfumato_semantic_masks_breast.py, unchanged);
  4. restriction to the transcript rectangle (step 03).
Outputs in outputs/06_masks/<encoder>/: he_mask_<compartment>.png (0/255, full resolution), summary.json.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfumato_he.config import load_config, out_dir, to_internal  # noqa: E402
from sfumato_he import masks as mk  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--encoder", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    k = int(cfg["sfumato"]["K"])
    m = cfg["masks"]
    outputs = Path(cfg["paths"]["outputs_dir"])
    out = out_dir(cfg, "06_masks", args.encoder)
    paper = mk.load_mask_module(cfg["paths"]["sfumato_dir"])
    width, height = cfg["xenium"]["image_size_px"]
    rect = json.loads((outputs / "03_selection" / "transcript_rectangle.json").read_text())["rectangle_xmin_ymin_xmax_ymax"]
    agg = np.load(outputs / "05_maps" / args.encoder / f"aggregated_K{k}.npz")
    P, den, centre = agg["P"], agg["weight_sum"], agg["centre"]
    b = float(m["reference_scale_px"])
    min_object_px, max_hole_px = int(round((3 * b) ** 2)), int(round((4 * b) ** 2))
    domain = mk.rectangle_mask(rect, width, height)

    summary = {"encoder": args.encoder, "K": k, "reference_scale_px": b, "min_object_px": min_object_px,
               "max_hole_px": max_hole_px, "low_threshold": m["low_threshold"], "high_threshold": m["high_threshold"],
               "threshold_scale": m["threshold_scale"], "transcript_rectangle": rect, "compartments": {}}
    for comp in cfg["compartments"]:
        ids = cfg["encoders"][args.encoder]["cluster_groups"][comp]
        grid = np.nan_to_num(P[..., to_internal(ids)].sum(axis=-1), nan=0.0)
        grid[~(centre & (den > 0))] = 0.0
        grid = np.clip(grid, 0.0, 1.0).astype(np.float32)
        raw = mk.project_grid_to_xenium(grid, float(agg["x0"]), float(agg["y0"]), float(agg["sub_native"]),
                                        cfg["xenium"]["he_to_xenium_affine"], width, height)
        rec, low_used, high_used, max_val = paper.reconstruction_mask(raw, m["low_threshold"], m["high_threshold"],
                                                                      m["threshold_scale"])
        del raw
        gc.collect()
        mask = paper.clean_binary_mask(rec, min_object_px, max_hole_px)
        st = {"clusters_1based": ids, "map_max": max_val, "low_used": low_used, "high_used": high_used,
              "px_removed": int((rec & ~mask).sum()), "px_filled": int((mask & ~rec).sum()),
              "px_outside_rectangle": int((mask & ~domain).sum())}
        del rec
        mask &= domain
        st["area_px"] = int(mask.sum())
        paper.save_mask(mask, out / f"he_mask_{comp}.png")
        summary["compartments"][comp] = st
        print(f"{args.encoder} {comp}: clusters {ids}, {st['area_px']} px", flush=True)
        del mask
        gc.collect()
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
