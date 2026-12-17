"""Glue: run the three handcrafted families on one preprocessed image and name every column."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..preprocessing import to_gray
from . import colour, gradients, texture

FAMILIES = ("colour", "lbp", "glcm", "hog", "phog")


@dataclass
class HandcraftedParams:
    colour: dict = field(default_factory=lambda: {"rgb_bins": 16, "hue_bins": 18})
    lbp: dict = field(default_factory=lambda: {"P": 8, "R": 1.0, "grid": (3, 3)})
    glcm: dict = field(default_factory=lambda: {"levels": 8, "distances": (1, 2), "angles": (0, 45, 90, 135)})
    hog: dict = field(default_factory=lambda: {"cells_per_side": 8, "block": 2, "bins": 9})
    phog: dict = field(default_factory=lambda: {"cells_per_side": 8, "bins": 9, "pool": 4})

    def to_dict(self) -> dict:
        return {
            "colour": dict(self.colour),
            "lbp": {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.lbp.items()},
            "glcm": {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.glcm.items()},
            "hog": dict(self.hog),
            "phog": dict(self.phog),
        }


def extract_all(rgb: np.ndarray, params: HandcraftedParams | None = None, timings: dict | None = None) -> dict[str, np.ndarray]:
    """Return {family: vector} for one preprocessed RGB image; optionally accumulate per-family seconds."""
    params = params or HandcraftedParams()
    gray = to_gray(rgb)
    out = {}
    t = time.perf_counter()
    out["colour"] = colour.extract(rgb, **params.colour)
    t1 = time.perf_counter()
    out["lbp"] = texture.lbp_features(gray, **params.lbp)
    t2 = time.perf_counter()
    out["glcm"] = texture.glcm_features(gray, **params.glcm)
    t3 = time.perf_counter()
    out["hog"] = gradients.hog_features(gray, **params.hog)
    t4 = time.perf_counter()
    out["phog"] = gradients.pooled_hog_features(gray, **params.phog)
    t5 = time.perf_counter()
    if timings is not None:
        for k, dt in zip(FAMILIES, (t1 - t, t2 - t1, t3 - t2, t4 - t3, t5 - t4)):
            timings[k] = timings.get(k, 0.0) + dt
    return out


def family_names(params: HandcraftedParams | None = None) -> dict[str, list[str]]:
    params = params or HandcraftedParams()
    return {
        "colour": colour.names(**params.colour),
        "lbp": texture.lbp_names(**params.lbp),
        "glcm": texture.glcm_names(**params.glcm),
        "hog": gradients.hog_names(**params.hog),
        "phog": gradients.pooled_hog_names(**params.phog),
    }


def feature_names(params: HandcraftedParams | None = None) -> list[str]:
    fn = family_names(params)
    return [n for f in FAMILIES for n in fn[f]]


def concat(features: dict[str, np.ndarray]) -> np.ndarray:
    return np.concatenate([features[f] for f in FAMILIES]).astype(np.float32)


def family_descriptions(params: HandcraftedParams | None = None) -> dict[str, str]:
    params = params or HandcraftedParams()
    p = params
    return {
        "colour": "channel moments and normalised histograms of RGB and HSV (see per-column note)",
        "lbp": (
            f"uniform LBP (P={p.lbp['P']}, R={p.lbp['R']}, bilinear sampling, {texture.n_lbp_bins(p.lbp['P'])} bins) "
            f"normalised histogram on the full grey image and on a {p.lbp['grid'][0]}x{p.lbp['grid'][1]} grid of cells"
        ),
        "glcm": (
            f"GLCM on grey quantised to {p.glcm['levels']} levels, symmetric and normalised, distances {list(p.glcm['distances'])}, "
            f"angles {list(p.glcm['angles'])} deg; statistics contrast, homogeneity, energy (sqrt ASM), correlation, entropy (bits)"
        ),
        "hog": (
            f"HOG: centred-difference gradients, unsigned {p.hog['bins']}-bin orientation with linear bin interpolation, "
            f"{p.hog['cells_per_side']}x{p.hog['cells_per_side']} cells, {p.hog['block']}x{p.hog['block']}-cell blocks stride 1, L2-Hys"
        ),
        "phog": (
            f"pooled HOG: un-normalised {p.phog['cells_per_side']}x{p.phog['cells_per_side']} cell histograms average-pooled to "
            f"{p.phog['pool']}x{p.phog['pool']} then L2-normalised"
        ),
    }
