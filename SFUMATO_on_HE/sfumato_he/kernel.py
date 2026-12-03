"""Aggregation of tile posteriors on the 64 x 64 px subtile grid, and SFUMATO colour mixing.

Geometry (tile px = 0.5 um/px): tile 256, stride 128, so every tile covers 4 x 4 subtiles of 64 px
and its central 128 px are its central 2 x 2 subtiles. Since the stride is 2 subtiles, every subtile
is covered by up to 4 overlapping tiles, at a different position (row, col) inside each of them.

For each subtile s and cluster k:
    P[s, k] = sum_t kernel[r_t(s), c_t(s)] * post[t, k] / sum_t kernel[r_t(s), c_t(s)]
where the sums run over the selected tiles t covering s and (r_t(s), c_t(s)) is the position of s
inside tile t. The division by the sum of the weights present keeps P a probability vector where
neighbouring tiles are missing. Maps and masks use only the subtiles inside the central 128 px of
at least one selected tile ("centre" subtiles).
"""
from __future__ import annotations

import numpy as np

SUBTILES_PER_TILE = 4


def kernel_matrix(cfg: dict) -> np.ndarray:
    """The 4 x 4 kernel of the configuration (weights x divisor, divided by divisor)."""
    k = np.asarray(cfg["kernel"]["weights"], dtype=float) / float(cfg["kernel"]["divisor"])
    if k.shape != (SUBTILES_PER_TILE, SUBTILES_PER_TILE):
        raise ValueError(f"kernel must be 4 x 4, got {k.shape}")
    return k


def subtile_geometry(tile_xy_native: np.ndarray, tile_native: int, step_native: int) -> dict:
    """Subtile grid covering all tiles. tile (x, y) = level-0 top-left; one subtile = tile_native / 4 px."""
    sub = tile_native // SUBTILES_PER_TILE
    if sub * SUBTILES_PER_TILE != tile_native or step_native != 2 * sub:
        raise ValueError(f"expected tile = 4 subtiles and stride = 2 subtiles, got {tile_native}, {step_native}")
    x0, y0 = tile_xy_native.min(axis=0)
    dx, dy = tile_xy_native[:, 0] - x0, tile_xy_native[:, 1] - y0
    if np.any(dx % sub) or np.any(dy % sub):
        raise ValueError("tiles are not aligned on the subtile grid")
    ix, iy = (dx // sub).astype(int), (dy // sub).astype(int)
    return {"x0": int(x0), "y0": int(y0), "sub_native": int(sub), "ix": ix, "iy": iy,
            "nx": int(ix.max()) + SUBTILES_PER_TILE, "ny": int(iy.max()) + SUBTILES_PER_TILE}


def aggregate(post: np.ndarray, geom: dict, kernel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted average of the tile posteriors on the subtile grid.

    post: (n_tiles, K). Returns P (ny, nx, K) float32 (NaN where no tile contributes) and the
    weight sum (ny, nx).
    """
    ny, nx, k = geom["ny"], geom["nx"], post.shape[1]
    n = SUBTILES_PER_TILE
    num = np.zeros((ny, nx, k), dtype=np.float64)
    den = np.zeros((ny, nx), dtype=np.float64)
    w3 = kernel[:, :, None]
    for t, (ix, iy) in enumerate(zip(geom["ix"], geom["iy"])):
        num[iy:iy + n, ix:ix + n] += w3 * post[t].astype(np.float64)
        den[iy:iy + n, ix:ix + n] += kernel
    with np.errstate(invalid="ignore", divide="ignore"):
        P = num / den[:, :, None]
    P[den <= 0] = np.nan
    return P.astype(np.float32), den


def centre_subtiles(geom: dict) -> np.ndarray:
    """Subtiles inside the central 128 px (central 2 x 2 subtiles) of at least one tile."""
    m = np.zeros((geom["ny"], geom["nx"]), dtype=bool)
    for ix, iy in zip(geom["ix"], geom["iy"]):
        m[iy + 1:iy + 3, ix + 1:ix + 3] = True
    return m


def top2(P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised SFUMATO top2_from_proba on (..., K): 0-based indices and probabilities."""
    order = np.argsort(P, axis=-1)
    c1, c2 = order[..., -1], order[..., -2]
    p1 = np.take_along_axis(P, c1[..., None], -1)[..., 0]
    p2 = np.take_along_axis(P, c2[..., None], -1)[..., 0]
    return c1, c2, p1, p2


def color_mixed(c1, c2, p1, p2, rgb: np.ndarray, alpha: float = 50.0, eps: float = 1e-12) -> np.ndarray:
    """Vectorised SFUMATO color_mix_top2_log -> uint8 RGB (same formula and truncation). rgb: (K, 3) in 0..1."""
    w1 = np.log1p(alpha * p1)[..., None]
    w2 = np.log1p(alpha * p2)[..., None]
    mix = (rgb[c1] * w1 + rgb[c2] * w2) / (w1 + w2 + eps)
    return (np.clip(mix, 0, 1) * 255).astype(np.uint8)


def sample_on_xenium_grid(grid: np.ndarray, geom: dict, affine: np.ndarray, width: int, height: int,
                          downsample: int) -> np.ndarray:
    """Nearest-subtile sampling of a subtile grid (ny, nx, ...) at the centres of a downsampled
    Xenium-frame image (width // downsample x height // downsample); 0 outside the grid."""
    inv = np.linalg.inv(np.asarray(affine, dtype=np.float64))
    h, w = height // downsample, width // downsample
    xc = (np.arange(w) + 0.5) * downsample
    yc = (np.arange(h)[:, None] + 0.5) * downsample
    xh = inv[0, 0] * xc[None, :] + inv[0, 1] * yc + inv[0, 2]
    yh = inv[1, 0] * xc[None, :] + inv[1, 1] * yc + inv[1, 2]
    ix = np.floor((xh - geom["x0"]) / geom["sub_native"]).astype(int)
    iy = np.floor((yh - geom["y0"]) / geom["sub_native"]).astype(int)
    ok = (ix >= 0) & (ix < grid.shape[1]) & (iy >= 0) & (iy < grid.shape[0])
    out = np.zeros((h, w) + grid.shape[2:], dtype=grid.dtype)
    out[ok] = grid[iy[ok], ix[ok]]
    return out
