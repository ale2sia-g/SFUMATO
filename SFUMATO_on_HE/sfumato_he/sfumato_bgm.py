"""SFUMATO shared-BGM step on tile embeddings.

Repeats the steps of SFUMATO's run_bgm (run_bgm_gpu.py) in the same order, calling SFUMATO's own
functions unchanged (imported from the repository root):
  1. BayesianGaussianMixtureTorch (k-means++ init, diagonal covariance, Dirichlet process prior,
     seed, max_iter 1000, tol 1e-2)
  2. soft_cluster_centroids -> safe_cosine_pdist -> normalize_condensed
  3. scipy linkage(optimal_ordering=True); leaf_rank_from_linkage; get_continuous_colormap_func
  4. for the cut K: colors_for_cut -> merge_probabilities_from_labels -> merge_centroids_by_groups
     -> top2_from_proba -> color_mix_top2_log
Unlike run_bgm, it writes one row per tile (no transcript tables, no .h5ad) and keeps the full
posteriors. Cluster IDs are written 1-based (cluster, second_cluster, post1..postK).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage


def import_sfumato(sfumato_dir: str | Path):
    """Import SFUMATO's BGM class and utils_bgm from the repository root."""
    if str(sfumato_dir) not in sys.path:
        sys.path.insert(0, str(sfumato_dir))
    from bgm.bgm_pure_torch_lb import BayesianGaussianMixtureTorch
    import utils_bgm
    return BayesianGaussianMixtureTorch, utils_bgm


def run_shared_bgm(X: np.ndarray, tile_table: pd.DataFrame, k: int, n_components: int, outdir: Path,
                   sfumato_dir: str | Path, weight_prior: float, seed: int, merge_method: str,
                   colormap: tuple, alpha: float, device: str) -> dict:
    """Fit the BGM with `n_components` components on X (N x d), merge to K clusters, write outputs."""
    BGM, ub = import_sfumato(sfumato_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "images").mkdir(exist_ok=True)

    bgm = BGM(n_components=n_components, n_init=1, init_params="k-means++", covariance_type="diag",
              weight_concentration_prior_type="dirichlet_process", weight_concentration_prior=weight_prior,
              random_state=seed, max_iter=1000, verbose=1, verbose_interval=10, tol=1e-2,
              batch_size=None, device=device)
    bgm.fit(X)
    proba_bgm = bgm.predict_proba(X)
    print(f"BGM: {n_components} components, converged {bgm.converged_}, n_iter {bgm.n_iter_}, "
          f"lower bound {bgm.lower_bound_:.4f}", flush=True)
    comp_cols = [f"comp{j}" for j in range(n_components)]
    pd.concat([tile_table.reset_index(drop=True), pd.DataFrame(proba_bgm, columns=comp_cols)], axis=1) \
        .to_csv(outdir / f"posteriors_{n_components}_components.csv", index=False)

    centroids_bgm, masses_bgm = ub.soft_cluster_centroids(X, proba_bgm)
    d_all = ub.normalize_condensed(ub.safe_cosine_pdist(centroids_bgm))
    Z = linkage(d_all, method=merge_method, optimal_ordering=True)
    np.save(outdir / "linkage_Z.npy", Z)
    leaf_rank = ub.leaf_rank_from_linkage(Z)
    color_func = ub.get_continuous_colormap_func(cmap_name=colormap[0], start=colormap[1], end=colormap[2])
    ub.plot_cut_dendrogram(Z=Z, k=k, color_func=color_func, path=outdir / "images" / f"cut_dendrogram_K{k}.png",
                           title=f"shared dendrogram cut to K={k}", branch_linewidth=3.0)
    pd.DataFrame({"component": np.arange(n_components), "weight": bgm.weights_, "soft_mass": masses_bgm}).to_csv(
        outdir / f"components_{n_components}_weights_masses.csv", index=False)

    merge_labels, spans, colors_hex_by_label, colors_rgb_by_label = ub.colors_for_cut(Z, k, leaf_rank, color_func)
    uniq = np.unique(merge_labels)
    proba, groups = ub.merge_probabilities_from_labels(proba_bgm, merge_labels)
    _, masses_final = ub.merge_centroids_by_groups(centroids_bgm, masses_bgm, groups)
    actual_k = proba.shape[1]
    if actual_k != k:
        raise RuntimeError(f"cut gave {actual_k} clusters, expected {k}")
    rgb = [colors_rgb_by_label[int(lab)] for lab in uniq]
    hexc = [colors_hex_by_label[int(lab)] for lab in uniq]
    cluster, second, p1, p2 = ub.top2_from_proba(proba)

    df = tile_table.reset_index(drop=True).copy()
    df["cluster"], df["second_cluster"] = cluster + 1, second + 1          # 1-based
    df["p1"], df["p2"] = p1, p2
    df["color_hard"] = [hexc[int(c)] for c in cluster]
    df["color_mixed"] = [ub.color_mix_top2_log(rgb[int(a)], rgb[int(b)], x1, x2, alpha=alpha)
                         for a, b, x1, x2 in zip(cluster, second, p1, p2)]
    for j in range(actual_k):
        df[f"post{j + 1}"] = proba[:, j]                                     # post1..postK
    df.to_csv(outdir / f"tiles_K{k}.csv", index=False)

    rgb_arr = np.asarray(rgb, dtype=float)
    pd.DataFrame({"cluster": np.arange(actual_k) + 1, "merge_label": uniq.astype(int), "color_hex": hexc,
                  "color_r": rgb_arr[:, 0], "color_g": rgb_arr[:, 1], "color_b": rgb_arr[:, 2],
                  "soft_mass": masses_final,
                  "components": [",".join(str(int(c)) for c in spans[int(lab)]["members"]) for lab in uniq]}
                 ).to_csv(outdir / f"clusters_K{k}.csv", index=False)
    summary = {"n_components": n_components, "K": k, "converged": bool(bgm.converged_), "n_iter": int(bgm.n_iter_),
               "lower_bound": float(bgm.lower_bound_),
               "tiles_per_cluster_1based": {int(c) + 1: int(n) for c, n in
                                            enumerate(np.bincount(cluster, minlength=actual_k))},
               "median_p1": float(np.median(p1))}
    with open(outdir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
