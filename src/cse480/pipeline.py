"""Batch helpers shared by the Milestone 1 scripts: parallel handcrafted extraction and timing."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .config import TABLES_DIR
from .data import load_image, load_split
from .descriptors.handcrafted import FAMILIES, HandcraftedParams, extract_all
from .preprocessing import PreprocessConfig, preprocess


def _one(image_id: str, cfg: PreprocessConfig, params: HandcraftedParams) -> tuple[dict[str, np.ndarray], dict[str, float], float]:
    t0 = time.perf_counter()
    rgb = load_image(image_id)
    t_load = time.perf_counter() - t0
    t1 = time.perf_counter()
    img = preprocess(rgb, cfg)
    t_pre = time.perf_counter() - t1
    timings: dict[str, float] = {}
    feats = extract_all(img, params, timings)
    timings["preprocess"] = t_pre
    timings["load"] = t_load
    return feats, timings, t_pre


def extract_handcrafted_split(
    split: str, cfg: PreprocessConfig, params: HandcraftedParams | None = None, n_jobs: int = -1
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, float]]:
    """Return ({family: (n, d) matrix}, labels, {stage: seconds per image}) for one split."""
    from joblib import Parallel, delayed

    params = params or HandcraftedParams()
    ids, labels = load_split(split)
    results = Parallel(n_jobs=n_jobs, batch_size=16)(delayed(_one)(i, cfg, params) for i in ids)
    X = {f: np.stack([r[0][f] for r in results]).astype(np.float32) for f in FAMILIES}
    totals: dict[str, float] = {}
    for _, timings, _ in results:
        for k, v in timings.items():
            totals[k] = totals.get(k, 0.0) + v
    per_image = {k: v / len(ids) for k, v in totals.items()}
    per_image["handcrafted"] = sum(per_image[f] for f in FAMILIES)
    return X, labels, per_image


def save_table(df, name: str, out_dir: Path = TABLES_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.csv"
    df.to_csv(path, index=False)
    return path


def save_json(obj, name: str, out_dir: Path = TABLES_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)
    return path


def load_json(name: str, out_dir: Path = TABLES_DIR):
    with open(out_dir / f"{name}.json", encoding="utf-8") as fh:
        return json.load(fh)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if hasattr(o, "to_dict"):
        return o.to_dict()
    raise TypeError(type(o))
