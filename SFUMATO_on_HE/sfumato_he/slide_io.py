"""Lossless copy of the H&E OME-TIFF as a plain pyramidal TIFF that OpenSlide can open.

OpenSlide (used by TRIDENT) does not open the 10x OME-TIFF (big-endian, pyramid stored as SubIFDs).
The copy keeps every pyramid level and every pixel; only the container changes.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import tifffile


def ome_mpp(path: str | Path) -> float | None:
    """PhysicalSizeX (um/px) from the OME-XML of the slide, or None."""
    with tifffile.TiffFile(path) as tif:
        xml = tif.ome_metadata or ""
    m = re.search(r'PhysicalSizeX="([^"]+)"', xml)
    return float(m.group(1)) if m else None


def write_openslide_pyramid(src_path: str | Path, dst_path: str | Path, mpp_um: float,
                            tile_px: int = 512, compression: str = "zlib") -> list[dict]:
    """Write every level of the OME-TIFF pyramid as a top-level IFD (same pixels, tiled, zlib, BigTIFF).

    Resolution tags in pixels per centimetre: 1e4 / (mpp_um * downsample). Each level is read fully
    into RAM (level 0 of the breast slide is ~2.2 GB). Returns one dict per level.
    """
    src_path, dst_path = Path(src_path), Path(dst_path)
    if dst_path.exists():
        raise FileExistsError(f"{dst_path} already exists: not overwriting")
    written = []
    with tifffile.TiffFile(src_path) as src, tifffile.TiffWriter(dst_path, bigtiff=True) as dst:
        levels = src.series[0].levels
        height0, width0 = levels[0].shape[:2]
        for i, level in enumerate(levels):
            pixels = level.asarray()
            h, w = pixels.shape[:2]
            mpp_x = mpp_um * width0 / w
            mpp_y = mpp_um * height0 / h
            dst.write(pixels, photometric="rgb", planarconfig="contig", tile=(tile_px, tile_px),
                      compression=compression, resolution=(1e4 / mpp_x, 1e4 / mpp_y),
                      resolutionunit="CENTIMETER", subfiletype=0 if i == 0 else 1,
                      description=f"Lossless copy of {src_path.name}, pyramid level {i}", metadata=None)
            written.append({"level": i, "height": h, "width": w, "mpp_x": mpp_x, "mpp_y": mpp_y})
            del pixels
    return written


def levels_identical(src_path: str | Path, dst_path: str | Path) -> list[dict]:
    """Compare every pyramid level of the OME-TIFF with the copy."""
    results = []
    with tifffile.TiffFile(src_path) as src, tifffile.TiffFile(dst_path) as dst:
        src_levels = src.series[0].levels
        if len(dst.pages) != len(src_levels):
            raise ValueError(f"copy has {len(dst.pages)} pages, source has {len(src_levels)} levels")
        for i, level in enumerate(src_levels):
            a = level.asarray()
            b = dst.pages[i].asarray()
            same_shape = a.shape == b.shape
            n_diff = int(np.count_nonzero(a != b)) if same_shape else -1
            results.append({"level": i, "identical": bool(same_shape and n_diff == 0), "n_different_values": n_diff})
            del a, b
    return results
