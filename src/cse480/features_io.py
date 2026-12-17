"""Feature matrices on disk and the feature dictionary (Milestone 1, section 5).

Layout of ``features/``::

    <method>_<split>_X.npy      float32 (n_images, n_features)
    <method>_<split>_y.npy      int64   (n_images,)
    <method>_meta.json          extraction settings, time per image, resolution
    feature_dictionary.json     one entry per column of ALL (see ``FEATURE_DICTIONARY_SCHEMA``)

Methods: ``colour, lbp, glcm, hog, phog, handcrafted, backbone, bovw, all``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import FEATURES_DIR

FEATURE_DICTIONARY_SCHEMA = {
    "index": "integer, column position in the ALL matrix",
    "name": "string, unique column name",
    "method": "string, one of handcrafted / backbone / bovw",
    "family": "string, finer group: colour, lbp, glcm, hog, phog, backbone, bovw",
    "computation": "string, how the value is computed",
    "preprocessing": "string, preprocessing pipeline applied before extraction",
    "resolution": "string, image size the value was computed at",
}


def save_matrix(method: str, split: str, X: np.ndarray, y: np.ndarray, features_dir: Path = FEATURES_DIR) -> None:
    np.save(features_dir / f"{method}_{split}_X.npy", np.asarray(X, dtype=np.float32))
    np.save(features_dir / f"{method}_{split}_y.npy", np.asarray(y, dtype=np.int64))


def load_matrix(method: str, split: str, features_dir: Path = FEATURES_DIR) -> tuple[np.ndarray, np.ndarray]:
    X = np.load(features_dir / f"{method}_{split}_X.npy")
    y = np.load(features_dir / f"{method}_{split}_y.npy")
    return X, y


def save_meta(method: str, meta: dict, features_dir: Path = FEATURES_DIR) -> None:
    with open(features_dir / f"{method}_meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)


def load_meta(method: str, features_dir: Path = FEATURES_DIR) -> dict:
    with open(features_dir / f"{method}_meta.json", encoding="utf-8") as fh:
        return json.load(fh)


def make_entries(
    names: list[str],
    method: str,
    family: str,
    computation: str | dict[str, str],
    preprocessing: str,
    resolution: str,
    start_index: int = 0,
) -> list[dict]:
    """Build dictionary entries for a block of columns. ``computation`` may map name prefixes to notes."""
    entries = []
    for i, name in enumerate(names):
        if isinstance(computation, dict):
            note = next((v for k, v in sorted(computation.items(), key=lambda kv: -len(kv[0])) if name.startswith(k)), "")
        else:
            note = computation
        entries.append(
            {
                "index": start_index + i,
                "name": name,
                "method": method,
                "family": family,
                "computation": note,
                "preprocessing": preprocessing,
                "resolution": resolution,
            }
        )
    return entries


def save_feature_dictionary(entries: list[dict], features_dir: Path = FEATURES_DIR) -> None:
    payload = {"schema": FEATURE_DICTIONARY_SCHEMA, "n_features": len(entries), "features": entries}
    with open(features_dir / "feature_dictionary.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)


def load_feature_dictionary(features_dir: Path = FEATURES_DIR) -> dict:
    with open(features_dir / "feature_dictionary.json", encoding="utf-8") as fh:
        return json.load(fh)
