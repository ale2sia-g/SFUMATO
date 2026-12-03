#!/usr/bin/env python
"""Step 00 - lossless copy of the H&E OME-TIFF that OpenSlide (TRIDENT) can open.

    python scripts/00_convert_slide.py --config configs/he_breast.json

Writes paths.slide_openslide_tiff (same pixels and pyramid levels, one top-level IFD per level) and
checks that every level is pixel-identical to the OME-TIFF. ~5 GB RAM. CPU environment.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfumato_he.config import load_config, out_dir  # noqa: E402
from sfumato_he.slide_io import levels_identical, ome_mpp, write_openslide_pyramid  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    src, dst = cfg["paths"]["slide_ome_tiff"], cfg["paths"]["slide_openslide_tiff"]
    mpp = ome_mpp(src)
    if mpp is None or abs(mpp - cfg["slide"]["mpp_um"]) > 1e-6:
        raise SystemExit(f"pixel size in the OME-TIFF ({mpp}) differs from the configuration ({cfg['slide']['mpp_um']})")
    written = write_openslide_pyramid(src, dst, cfg["slide"]["mpp_um"])
    comparison = levels_identical(src, dst)
    report = {"source": str(src), "copy": str(dst), "levels": written, "comparison": comparison}
    (out_dir(cfg, "00_slide") / "conversion_report.json").write_text(json.dumps(report, indent=2))
    if not all(c["identical"] for c in comparison):
        raise SystemExit("the copy is NOT pixel-identical to the source")
    print(f"OK: {len(written)} levels pixel-identical -> {dst}")


if __name__ == "__main__":
    main()
