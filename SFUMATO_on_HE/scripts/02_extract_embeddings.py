#!/usr/bin/env python
"""Step 02 - foundation-model embeddings (CLS) of every tile (GPU environment, TRIDENT).

    python scripts/02_extract_embeddings.py --config configs/he_breast.json --encoder gigapath
    python scripts/02_extract_embeddings.py --config configs/he_breast.json --encoder uni2h

Tiles of step 01 are read at level 0 (352 px), resized to 256 px with cv2.INTER_AREA and passed to
the encoder (both encoders see the central 224 px, see sfumato_he/extraction.py), with TRIDENT's
autocast precision. Output: outputs/02_embeddings/<encoders.<name>.embeddings_file> with datasets
`coords` (N, 2, level-0 top-left, same order as tiles_coords.h5) and `cls` (N, D) float32.
Model weights are downloaded by TRIDENT from Hugging Face (gated models: access and HF token needed).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfumato_he.config import load_config, out_dir  # noqa: E402
from sfumato_he import extraction as ex  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--encoder", required=True, choices=sorted(ex.TRIDENT_NAMES))
    args = ap.parse_args()
    cfg = load_config(args.config)
    t = cfg["tiling"]
    out_h5 = out_dir(cfg, "02_embeddings") / cfg["encoders"][args.encoder]["embeddings_file"]
    if out_h5.exists():
        raise SystemExit(f"{out_h5} exists; not overwriting")

    with h5py.File(Path(cfg["paths"]["outputs_dir"]) / "01_tiles" / "tiles_coords.h5", "r") as f:
        coords = f["coords"][:]
        attrs = dict(f["coords"].attrs)
    size_native = int(attrs["patch_size_native"])

    from trident.patch_encoder_models import encoder_factory
    device = t["device"]
    encoder = encoder_factory(ex.TRIDENT_NAMES[args.encoder]).to(device).eval()
    precision = encoder.precision
    transform = ex.encoder_transform(args.encoder, encoder, t["encoder_input_px"])
    print(f"{args.encoder}: {len(coords)} tiles, {size_native} level-0 px -> {t['tile_px']} px; "
          f"transform {transform}; precision {precision}", flush=True)

    ds = ex.TileDataset(str(cfg["paths"]["slide_openslide_tiff"]), coords, size_native, t["tile_px"], transform)
    dl = DataLoader(ds, batch_size=t["batch_size"], num_workers=t["num_workers"], shuffle=False, pin_memory=True)
    cls, k, t0 = None, 0, time.time()
    with torch.inference_mode():
        for x in dl:
            with torch.autocast(device_type="cuda", dtype=precision, enabled=(precision != torch.float32)):
                z = encoder(x.to(device, non_blocking=True))
            if cls is None:
                cls = np.zeros((len(coords), z.shape[1]), dtype=np.float32)
            cls[k:k + len(x)] = z.float().cpu().numpy()
            k += len(x)
    if k != len(coords) or not np.isfinite(cls).all():
        raise SystemExit("extraction incomplete or non-finite values")
    with h5py.File(out_h5, "w") as f:
        f.create_dataset("coords", data=coords)
        f.create_dataset("cls", data=cls)
        for kk, v in attrs.items():
            f["coords"].attrs[kk] = v
        f.attrs["encoder"] = args.encoder
        f.attrs["trident_encoder"] = ex.TRIDENT_NAMES[args.encoder]
        f.attrs["resize_native_to_tile"] = "cv2.INTER_AREA"
        f.attrs["precision"] = str(precision)
    print(f"{cls.shape} in {time.time() - t0:.0f} s -> {out_h5}")


if __name__ == "__main__":
    main()
