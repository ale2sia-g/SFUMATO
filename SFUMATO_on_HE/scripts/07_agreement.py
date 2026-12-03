#!/usr/bin/env python
"""Step 07 - agreement between pathologist (P), SFUMATO Xenium (X) and SFUMATO H&E (H) masks (CPU, ~16 GB).

    python scripts/07_agreement.py --config configs/he_breast.json

All masks are full-resolution Xenium-pixel images (0.2125 um/px), restricted to the transcript
rectangle (step 03) before any count:
  P = <xenium_semantic_masks_dir>/<prefix>_annotation_mask.png   pathologist annotations, rasterised
  X = <xenium_semantic_masks_dir>/<prefix>_mask.png              SFUMATO Xenium niche mask (K = 13)
  H = outputs/06_masks/<encoder>/he_mask_<compartment>.png       SFUMATO H&E mask
Dice (pairwise) = 2 |A & B| / (|A| + |B|)  (SFUMATO's dice_score);
three-way Dice   = 3 |P & X & H| / (|P| + |X| + |H|).
Seven mutually exclusive regions of P | X | H (code P + 2 X + 4 H), in px and mm^2, as a percentage of
P | X | H; xenium_he_only is also given as a percentage of X & H (= its share of the Xenium-H&E agreement).
Outputs in outputs/07_agreement/: dice.csv, regions.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfumato_he.config import load_config, out_dir  # noqa: E402
from sfumato_he import masks as mk  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--encoders", nargs="+", default=None, help="default: all encoders of the config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    outputs = Path(cfg["paths"]["outputs_dir"])
    out = out_dir(cfg, "07_agreement")
    paper = mk.load_mask_module(cfg["paths"]["sfumato_dir"])
    width, height = cfg["xenium"]["image_size_px"]
    mm2_per_px = (cfg["xenium"]["um_per_px"] * 1e-3) ** 2
    rect = json.loads((outputs / "03_selection" / "transcript_rectangle.json").read_text())["rectangle_xmin_ymin_xmax_ymax"]
    encoders = args.encoders or list(cfg["encoders"])
    mdir = Path(cfg["paths"]["xenium_semantic_masks_dir"])

    dice_rows, region_rows = [], []
    for comp, prefix in cfg["compartments"].items():
        domain = mk.rectangle_mask(rect, width, height)
        P = mk.read_mask(mdir / f"{prefix}_annotation_mask.png") & domain
        X = mk.read_mask(mdir / f"{prefix}_mask.png") & domain
        for enc in encoders:
            H = mk.read_mask(outputs / "06_masks" / enc / f"he_mask_{comp}.png") & domain
            n = mk.region_counts(P, X, H)
            nP, nX, nH = int(P.sum()), int(X.sum()), int(H.sum())
            union = int(n[1:].sum())
            dice_rows.append({"compartment": comp, "encoder": enc,
                              "clusters_1based": " ".join(map(str, cfg["encoders"][enc]["cluster_groups"][comp])),
                              "dice_pathologist_xenium": paper.dice_score(X, P),
                              "dice_pathologist_he": paper.dice_score(H, P),
                              "dice_xenium_he": paper.dice_score(H, X),
                              "dice_three_way": 3 * int(n[7]) / (nP + nX + nH),
                              "area_px_pathologist": nP, "area_px_xenium": nX, "area_px_he": nH,
                              "area_px_union": union})
            for code, name, logic in mk.REGIONS:
                region_rows.append({"compartment": comp, "encoder": enc, "region": name, "logic": logic,
                                    "px": int(n[code]), "area_mm2": n[code] * mm2_per_px,
                                    "pct_of_union": 100 * n[code] / union,
                                    "pct_of_xenium_and_he": (100 * n[code] / (n[6] + n[7])
                                                             if code in (6, 7) else float("nan"))})
            print(f"{comp} {enc}: " + ", ".join(f"{k} {v:.3f}" for k, v in dice_rows[-1].items()
                                                if k.startswith("dice")), flush=True)
            del H
        del P, X, domain
    pd.DataFrame(dice_rows).to_csv(out / "dice.csv", index=False)
    pd.DataFrame(region_rows).to_csv(out / "regions.csv", index=False)
    print(f"-> {out / 'dice.csv'}, {out / 'regions.csv'}")


if __name__ == "__main__":
    main()
