"""H&E <-> Xenium coordinates, tile geometry and the transcript rectangle.

Convention: points are (x, y) = (column, row) in pixels.
The 10x alignment matrix A maps H&E level-0 pixels to Xenium pixels (0.2125 um/px):
    [x_xen, y_xen, 1]^T = A @ [x_he, y_he, 1]^T
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape

CSV_CHUNK_ROWS = 5_000_000


def apply_affine(affine: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Apply a 3x3 affine to an (n, 2) array of (x, y) points."""
    xy = np.asarray(xy, dtype=np.float64)
    homogeneous = np.column_stack([xy, np.ones(len(xy))])
    return (homogeneous @ affine.T)[:, :2]


def load_tissue_polygons(geojson_path: str | Path) -> list:
    """Tissue polygons (level-0 px) in file order, as shapely geometries."""
    with open(geojson_path, "r", encoding="utf-8") as f:
        gj = json.load(f)
    return [shape(feat["geometry"]).buffer(0) for feat in gj["features"]]


def tile_boxes(coords: np.ndarray, size: float, centre_frac: float = 1.0) -> np.ndarray:
    """Shapely boxes for each tile; centre_frac < 1 gives the central square of that relative side."""
    margin = size * (1.0 - centre_frac) / 2.0
    x0 = coords[:, 0] + margin
    y0 = coords[:, 1] + margin
    side = size * centre_frac
    return shapely.box(x0, y0, x0 + side, y0 + side)


def fraction_inside(boxes: np.ndarray, region) -> np.ndarray:
    """Area fraction of each box inside `region`."""
    shapely.prepare(region)
    inter = shapely.area(shapely.intersection(boxes, region))
    return inter / shapely.area(boxes)


def tiles_in_xenium_px(coords: np.ndarray, size: float, affine: np.ndarray, centre_frac: float = 1.0) -> np.ndarray:
    """Tile squares mapped to Xenium px as polygons (the affine contains a flip and a small rotation)."""
    margin = size * (1.0 - centre_frac) / 2.0
    side = size * centre_frac
    polys = []
    for x, y in coords:
        x0, y0 = x + margin, y + margin
        corners = np.array([[x0, y0], [x0 + side, y0], [x0 + side, y0 + side], [x0, y0 + side]], dtype=float)
        xy = (np.column_stack([corners, np.ones(4)]) @ affine.T)[:, :2]
        polys.append(shapely.Polygon(xy))
    return np.array(polys, dtype=object)


def transcript_extent(transcripts_path: str | Path, um_per_px: float, control_pattern: str) -> tuple:
    """(xmin, xmax, ymin, ymax) of the transcripts in Xenium px.

    Reads the 10x `transcripts.csv.gz` (x_location, y_location in um, feature_name), drops control
    features matching `control_pattern`, converts um -> px (division by um_per_px) and takes the
    extremes on float32 values, as the published analysis did.
    """
    xmin = ymin = np.inf
    xmax = ymax = -np.inf
    reader = pd.read_csv(transcripts_path, usecols=["x_location", "y_location", "feature_name"],
                         chunksize=CSV_CHUNK_ROWS)
    for chunk in reader:
        chunk = chunk[~chunk["feature_name"].str.contains(control_pattern, na=False)]
        x = (chunk["x_location"] / um_per_px).to_numpy().astype(np.float32)
        y = (chunk["y_location"] / um_per_px).to_numpy().astype(np.float32)
        if len(x) == 0:
            continue
        xmin, xmax = min(xmin, float(x.min())), max(xmax, float(x.max()))
        ymin, ymax = min(ymin, float(y.min())), max(ymax, float(y.max()))
    return xmin, xmax, ymin, ymax


def transcript_rectangle(extent: tuple) -> list[float]:
    """Evaluation region [xmin, ymin, xmax, ymax] in Xenium px: the bounding rectangle of the
    transcripts, with negative minima clipped to 0."""
    xmin, xmax, ymin, ymax = extent
    return list(shapely.box(max(xmin, 0), max(ymin, 0), xmax, ymax).bounds)
