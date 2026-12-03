#!/usr/bin/env python
"""Step 05 - posterior aggregation on the 64 x 64 px subtile grid and SFUMATO colour maps (CPU).

    python scripts/05_aggregate_maps.py --config configs/he_breast.json --encoder gigapath
    python scripts/05_aggregate_maps.py --config configs/he_breast.json --encoder uni2h

Every selected tile contributes its K = 17 posteriors to the 4 x 4 subtiles it covers with the weights
of `kernel` (configs/he_breast.json); each subtile takes the weighted mean over the tiles covering it,
divided by the sum of the weights present (sfumato_he/kernel.py). Subtiles inside the central 128 px
of a selected tile are reported; colours = SFUMATO top-2 logarithmic mixing of the cluster colours.
Outputs in outputs/05_maps/<encoder>/:
  subtiles_K17.csv       one row per subtile: position (H&E level-0 and Xenium px), 1-based cluster and
                         second_cluster, p1, p2, color_mixed, post1..post17
  aggregated_K17.npz     subtile grid: P (ny, nx, 17), weight_sum, centre mask, x0, y0, subtile size (level-0 px)
  map_K17_xenium.png     colour map in the Xenium frame (y down), 1 px = `maps.downsample` Xenium px, black = no data
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfumato_he.config import load_config, out_dir  # noqa: E402
from sfumato_he import geometry as g  # noqa: E402
from sfumato_he import kernel as kn  # noqa: E402


def to_hex(rgb_u8: np.ndarray) -> list[str]:
    return ["#{:02x}{:02x}{:02x}".format(*map(int, c)) for c in rgb_u8]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--encoder", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    k = int(cfg["sfumato"]["K"])
    outputs = Path(cfg["paths"]["outputs_dir"])
    run = outputs / "04_sfumato" / args.encoder
    out = out_dir(cfg, "05_maps", args.encoder)
    tg = json.loads((outputs / "03_selection" / "tile_geometry.json").read_text())

    tiles = pd.read_csv(run / f"tiles_K{k}.csv")
    post = tiles[[f"post{j}" for j in range(1, k + 1)]].values                 # column j-1 = cluster j
    clusters = pd.read_csv(run / f"clusters_K{k}.csv").sort_values("cluster")
    rgb = clusters[["color_r", "color_g", "color_b"]].values.astype(float)    # row j-1 = cluster j

    geom = kn.subtile_geometry(tiles[["x", "y"]].values, tg["patch_size_native"], tg["step_native"])
    kernel = kn.kernel_matrix(cfg)
    P, den = kn.aggregate(post, geom, kernel)
    centre = kn.centre_subtiles(geom)
    np.savez_compressed(out / f"aggregated_K{k}.npz", P=P, weight_sum=den, centre=centre, kernel=kernel,
                        x0=geom["x0"], y0=geom["y0"], sub_native=geom["sub_native"])

    c1, c2, p1, p2 = kn.top2(np.nan_to_num(P, nan=0.0))
    colour = kn.color_mixed(c1, c2, p1, p2, rgb, alpha=cfg["sfumato"]["color_mix_alpha"])
    colour[~centre] = 0

    iy, ix = np.nonzero(centre)
    sub = geom["sub_native"]
    x_he = geom["x0"] + ix * sub
    y_he = geom["y0"] + iy * sub
    c_he = np.column_stack([x_he + sub / 2, y_he + sub / 2])
    c_xen = g.apply_affine(cfg["xenium"]["he_to_xenium_affine"], c_he)
    table = pd.DataFrame({"row": iy, "col": ix, "x_he": x_he, "y_he": y_he,
                          "centre_x_he": c_he[:, 0], "centre_y_he": c_he[:, 1],
                          "centre_x_xenium": c_xen[:, 0], "centre_y_xenium": c_xen[:, 1],
                          "cluster": c1[iy, ix] + 1, "second_cluster": c2[iy, ix] + 1,
                          "p1": p1[iy, ix], "p2": p2[iy, ix], "color_mixed": to_hex(colour[iy, ix])})
    for j in range(k):
        table[f"post{j + 1}"] = P[iy, ix, j]
    table.to_csv(out / f"subtiles_K{k}.csv", index=False)

    width, height = cfg["xenium"]["image_size_px"]
    img = kn.sample_on_xenium_grid(colour, geom, cfg["xenium"]["he_to_xenium_affine"], width, height,
                                   cfg["maps"]["downsample"])
    Image.fromarray(img).save(out / f"map_K{k}_xenium.png")
    print(f"{args.encoder}: {len(tiles)} tiles -> {len(table)} centre subtiles; "
          f"subtiles per cluster (1-based) {table['cluster'].value_counts().sort_index().to_dict()} -> {out}")


if __name__ == "__main__":
    main()
