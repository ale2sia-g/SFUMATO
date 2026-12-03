"""Configuration: configs/he_breast.json.

Relative paths in the "paths" section are resolved against the SFUMATO_on_HE folder.
Cluster IDs in the configuration are 1-based (1..K); SFUMATO works with 0-based
indices internally, so every script converts with `to_internal` / `to_public`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HE_ROOT = Path(__file__).resolve().parents[1]          # SFUMATO_on_HE/
REPO_ROOT = HE_ROOT.parent                             # SFUMATO repository


def _strip_comments(obj):
    if isinstance(obj, dict):
        return {k: _strip_comments(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [_strip_comments(v) for v in obj]
    return obj


def load_config(path: str | Path) -> dict:
    """Read the JSON config, drop '_comment' keys, resolve paths, convert the affine to a 3x3 array."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = _strip_comments(json.load(f))
    paths = {}
    for key, value in cfg["paths"].items():
        if value is None or value == "":
            paths[key] = None
            continue
        p = Path(value).expanduser()
        paths[key] = p if p.is_absolute() else (HE_ROOT / p).resolve()
    if paths.get("sfumato_dir") is None:
        paths["sfumato_dir"] = REPO_ROOT
    cfg["paths"] = paths
    affine = np.asarray(cfg["xenium"]["he_to_xenium_affine"], dtype=np.float64)
    if affine.shape != (3, 3):
        raise ValueError(f"he_to_xenium_affine must be 3x3, got {affine.shape}")
    cfg["xenium"]["he_to_xenium_affine"] = affine
    _check_groups(cfg)
    return cfg


def _check_groups(cfg: dict) -> None:
    k = int(cfg["sfumato"]["K"])
    for enc, e in cfg["encoders"].items():
        seen = []
        for name, ids in e["cluster_groups"].items():
            if any(not (1 <= i <= k) for i in ids):
                raise ValueError(f"{enc} {name}: cluster IDs must be 1..{k} (1-based), got {ids}")
            seen += ids
        if len(seen) != len(set(seen)):
            raise ValueError(f"{enc}: a cluster appears in more than one group")


def to_internal(ids_1based: list[int]) -> list[int]:
    """1-based published cluster IDs -> 0-based SFUMATO indices."""
    return [int(i) - 1 for i in ids_1based]


def to_public(ids_0based) -> np.ndarray:
    """0-based SFUMATO indices -> 1-based published cluster IDs."""
    return np.asarray(ids_0based) + 1


def out_dir(cfg: dict, *parts: str) -> Path:
    d = Path(cfg["paths"]["outputs_dir"]).joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d
