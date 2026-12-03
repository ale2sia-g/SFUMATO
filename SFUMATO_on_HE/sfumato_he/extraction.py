"""Tile grid, tile reading and encoder inputs (GPU environment: TRIDENT, torch, openslide, cv2).

Tiling: 256 px at 0.5 um/px read from the level-0 H&E (0.363788 um/px -> 352 native px), stride 128 px
at 0.5 um/px (176 native px, 50% overlap). Native tiles are resized to 256 px with cv2.INTER_AREA.
Encoder inputs (both encoders see the same central 224 px of the 256 px tile):
  gigapath : TRIDENT eval transform of the 256 px tile (Resize 256, CenterCrop 224, ImageNet normalisation);
  uni2h    : CenterCrop(224) of the 256 px tile, then TRIDENT's UNI2-h eval transform unchanged.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

TRIDENT_NAMES = {"gigapath": "gigapath", "uni2h": "uni_v2"}


def tile_grid(wsi, gdf_tissue, patch_px: int, dst_mpp: float, overlap_px: int, src_mpp: float,
              threshold: float = 0.0) -> tuple[np.ndarray, dict]:
    """Level-0 top-left (x, y) of every tile touching the tissue polygons (TRIDENT WSIPatcher)."""
    from trident.wsi_objects.WSIPatcher import WSIPatcher

    patcher = WSIPatcher(wsi, patch_px, src_pixel_size=src_mpp, dst_pixel_size=dst_mpp,
                         overlap=overlap_px, mask=gdf_tissue, coords_only=True, threshold=threshold)
    info = {"patch_px": patch_px, "dst_mpp": dst_mpp, "overlap_px": overlap_px, "src_mpp": src_mpp,
            "patch_size_native": int(patcher.patch_size_src), "overlap_native": int(patcher.overlap_src),
            "step_native": int(patcher.patch_size_src - patcher.overlap_src),
            "grid_cols_rows": [int(patcher.cols), int(patcher.rows)],
            "pyramid_level_read": int(patcher.level)}
    return np.asarray(patcher.valid_coords, dtype=np.int64), info


def resize_area(native: np.ndarray, out_px: int) -> Image.Image:
    """Native RGB tile -> out_px x out_px with cv2.INTER_AREA (mean of the covered native pixels)."""
    return Image.fromarray(cv2.resize(native, (out_px, out_px), interpolation=cv2.INTER_AREA))


def encoder_transform(name: str, encoder, crop_px: int):
    """Input transform of the 256 px tile for each encoder (see module docstring)."""
    if name == "gigapath":
        return encoder.eval_transforms
    if name == "uni2h":
        from torchvision import transforms
        return transforms.Compose([transforms.CenterCrop(crop_px), encoder.eval_transforms])
    raise ValueError(f"unknown encoder {name!r}")


class TileDataset(Dataset):
    """Reads one tile with OpenSlide (one handle per worker), resizes to tile_px, applies `transform`."""

    def __init__(self, slide_path: str, coords: np.ndarray, size_native: int, tile_px: int, transform):
        self.slide_path, self.coords, self.size_native = slide_path, coords, size_native
        self.tile_px, self.transform = tile_px, transform
        self._slide = None

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, i):
        import openslide
        if self._slide is None:
            self._slide = openslide.OpenSlide(self.slide_path)
        x, y = self.coords[i]
        native = np.asarray(self._slide.read_region((int(x), int(y)), 0,
                                                    (self.size_native, self.size_native)).convert("RGB"))
        return self.transform(resize_area(native, self.tile_px))
