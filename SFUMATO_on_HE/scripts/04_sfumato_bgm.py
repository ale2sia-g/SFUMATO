#!/usr/bin/env python
"""Step 04 - SFUMATO on the embeddings of the selected tiles (GPU environment: SFUMATO's torch BGM).

    python scripts/04_sfumato_bgm.py --config configs/he_breast.json --encoder gigapath
    python scripts/04_sfumato_bgm.py --config configs/he_breast.json --encoder uni2h

Entry point A: needs the embeddings file (outputs/02_embeddings/<embeddings_file>, or --embeddings)
and outputs/03_selection/selected_tiles.csv. Rows of the embeddings file are matched to the selected
tiles by their coordinates, so files with more tiles (e.g. every tile touching tissue) can be used.
  1. TruncatedSVD (20 components, random_state 8) of the CLS of the selected tiles (not centred,
     as in SFUMATO's preprocessing).
  2. SFUMATO shared BGM with 33 components (seed 8, Dirichlet process prior 1), soft-centroid
     complete-linkage cosine dendrogram cut at K = 17, SFUMATO colours (sfumato_he/sfumato_bgm.py).
Outputs in outputs/04_sfumato/<encoder>/: svd.npz, tiles_K17.csv (1-based cluster, second_cluster,
p1, p2, color_hard, color_mixed, post1..post17 per tile), clusters_K17.csv (1-based cluster, colours,
BGM components), posteriors_33_components.csv, linkage_Z.npy, summary.json, images/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfumato_he.config import load_config, out_dir  # noqa: E402
from sfumato_he.sfumato_bgm import run_shared_bgm  # noqa: E402

TILE_COLUMNS = ["tile", "row", "col", "x", "y", "centre_x_he", "centre_y_he", "centre_x_xenium", "centre_y_xenium",
                "xenium_frac_centre"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--embeddings", default=None, help="embeddings HDF5 (coords, cls); default: step-02 output")
    args = ap.parse_args()
    cfg = load_config(args.config)
    s = cfg["sfumato"]
    enc = cfg["encoders"][args.encoder]
    outputs = Path(cfg["paths"]["outputs_dir"])
    emb_file = Path(args.embeddings) if args.embeddings else outputs / "02_embeddings" / enc["embeddings_file"]
    out = out_dir(cfg, "04_sfumato", args.encoder)
    if (out / f"tiles_K{s['K']}.csv").exists():
        raise SystemExit(f"{out} already contains a run; not overwriting")

    sel = pd.read_csv(outputs / "03_selection" / "selected_tiles.csv")
    with h5py.File(emb_file, "r") as f:
        coords = f["coords"][:]
        cls_all = f["cls"][:]
    # rows of the embeddings file matched by tile coordinates, in the order of the selected tiles
    index = {(int(x), int(y)): i for i, (x, y) in enumerate(coords)}
    missing = [(x, y) for x, y in sel[["x", "y"]].values if (int(x), int(y)) not in index]
    if missing:
        raise SystemExit(f"{len(missing)} selected tiles are missing from the embeddings file, e.g. {missing[:3]}")
    rows = np.array([index[(int(x), int(y))] for x, y in sel[["x", "y"]].values])
    X = cls_all[rows].astype(np.float32)
    print(f"{args.encoder}: {len(sel)} selected tiles, embeddings {X.shape} from {emb_file}", flush=True)

    svd = TruncatedSVD(n_components=s["n_svd"], random_state=s["svd_seed"])
    X_svd = svd.fit_transform(X).astype(np.float32)
    np.savez_compressed(out / "svd.npz", X_svd=X_svd, components=svd.components_,
                        explained_variance_ratio=svd.explained_variance_ratio_, tile=sel["tile"].values)
    print(f"SVD {s['n_svd']}: explained variance {svd.explained_variance_ratio_.sum():.3f}", flush=True)

    params = {k: s[k] for k in ("n_svd", "svd_seed", "bgm_components", "bgm_weight_prior", "bgm_seed",
                                "merge_method", "colormap", "color_mix_alpha", "K", "device")}
    (out / "params.json").write_text(json.dumps({**params, "embeddings": str(emb_file)}, indent=2))
    summary = run_shared_bgm(X_svd, sel[TILE_COLUMNS], k=s["K"], n_components=s["bgm_components"], outdir=out,
                             sfumato_dir=cfg["paths"]["sfumato_dir"], weight_prior=s["bgm_weight_prior"],
                             seed=s["bgm_seed"], merge_method=s["merge_method"], colormap=tuple(s["colormap"]),
                             alpha=s["color_mix_alpha"], device=s["device"])
    print(f"K={s['K']}: tiles per cluster (1-based) {summary['tiles_per_cluster_1based']}")


if __name__ == "__main__":
    main()
