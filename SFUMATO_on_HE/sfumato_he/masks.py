"""Semantic masks in Xenium pixels and spatial agreement.

The mask extraction (two-threshold morphological reconstruction, removal of small objects, filling
of small holes, Dice) is not reimplemented: the functions are imported unchanged from
SFUMATO/make_masks/make_sfumato_semantic_masks_breast.py, the script that produces the Xenium masks,
so H&E and Xenium masks go through the same code.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

# 3-bit code: pathologist = 1, Xenium = 2, H&E = 4
REGIONS = [(7, "all_three", "P & X & H"), (6, "xenium_he_only", "~P & X & H"),
           (3, "pathologist_xenium_only", "P & X & ~H"), (5, "pathologist_he_only", "P & ~X & H"),
           (1, "pathologist_only", "P & ~X & ~H"), (2, "xenium_only", "~P & X & ~H"),
           (4, "he_only", "~P & ~X & H")]


def load_mask_module(sfumato_dir: str | Path):
    """Import SFUMATO/make_masks/make_sfumato_semantic_masks_breast.py as a module (unchanged)."""
    path = Path(sfumato_dir) / "make_masks" / "make_sfumato_semantic_masks_breast.py"
    spec = importlib.util.spec_from_file_location("sfumato_semantic_masks", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def project_grid_to_xenium(grid: np.ndarray, x0: float, y0: float, cell_native: float,
                           affine: np.ndarray, width: int, height: int,
                           rows_per_chunk: int = 1024) -> np.ndarray:
    """Nearest-cell projection of an H&E grid (cells of `cell_native` px from (x0, y0)) onto the full
    Xenium image: every Xenium pixel centre is mapped to H&E px with the inverse affine and takes the
    value of the cell it falls in (0 outside the grid). Returns float32 (height, width)."""
    inv = np.linalg.inv(np.asarray(affine, dtype=np.float64))
    ny, nx = grid.shape
    out = np.zeros((height, width), dtype=np.float32)
    xc = np.arange(width, dtype=np.float64) + 0.5
    for r0 in range(0, height, rows_per_chunk):
        r1 = min(height, r0 + rows_per_chunk)
        yc = np.arange(r0, r1, dtype=np.float64)[:, None] + 0.5
        xh = inv[0, 0] * xc[None, :] + inv[0, 1] * yc + inv[0, 2]
        yh = inv[1, 0] * xc[None, :] + inv[1, 1] * yc + inv[1, 2]
        ix = np.floor((xh - x0) / cell_native).astype(np.int64)
        iy = np.floor((yh - y0) / cell_native).astype(np.int64)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        block = np.zeros(ix.shape, dtype=np.float32)
        block[ok] = grid[iy[ok], ix[ok]]
        out[r0:r1] = block
    return out


def rectangle_mask(bounds: list[float], width: int, height: int) -> np.ndarray:
    """Pixels whose centre lies inside [xmin, ymin, xmax, ymax] (Xenium px)."""
    xmin, ymin, xmax, ymax = bounds
    xc = np.arange(width) + 0.5
    yc = np.arange(height) + 0.5
    return ((yc >= ymin) & (yc <= ymax))[:, None] & ((xc >= xmin) & (xc <= xmax))[None, :]


def read_mask(path: str | Path) -> np.ndarray:
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    return np.asarray(Image.open(path)) > 0


def region_counts(P: np.ndarray, X: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Pixel count of each code 0..7 (code = P + 2 X + 4 H)."""
    code = P.astype(np.uint8) + 2 * X.astype(np.uint8) + 4 * H.astype(np.uint8)
    return np.bincount(code.ravel(), minlength=8).astype(np.int64)
