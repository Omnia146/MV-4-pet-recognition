"""Family A: colour statistics.

Per channel of RGB and HSV: mean, standard deviation, skewness, excess kurtosis.
Plus a histogram per RGB channel and a hue histogram (bin counts are parameters).
All histograms are normalised to sum to one so they do not depend on resolution.
"""

from __future__ import annotations

import numpy as np

from ..preprocessing import histogram, to_hsv

RGB_CHANNELS = ("R", "G", "B")
HSV_CHANNELS = ("H", "S", "V")
MOMENTS = ("mean", "std", "skew", "kurt")


def channel_moments(x: np.ndarray) -> np.ndarray:
    """Mean, std, skewness and excess kurtosis of one channel (own formulas)."""
    v = np.asarray(x, dtype=np.float64).ravel()
    mean = v.mean()
    d = v - mean
    var = np.mean(d * d)
    std = np.sqrt(var)
    if std < 1e-12:
        return np.array([mean, 0.0, 0.0, 0.0], dtype=np.float32)
    skew = np.mean(d**3) / std**3
    kurt = np.mean(d**4) / var**2 - 3.0
    return np.array([mean, std, skew, kurt], dtype=np.float32)


def hue_histogram(hsv: np.ndarray, bins: int = 18) -> np.ndarray:
    """Hue histogram. OpenCV stores hue in [0, 180), so we bin that range directly."""
    h = hsv[..., 0].astype(np.int64).ravel()
    idx = (h * bins) // 180
    counts = np.bincount(idx, minlength=bins)[:bins].astype(np.float32)
    return counts / max(counts.sum(), 1.0)


def extract(rgb: np.ndarray, rgb_bins: int = 16, hue_bins: int = 18) -> np.ndarray:
    hsv = to_hsv(rgb)
    parts = []
    for c in range(3):
        parts.append(channel_moments(rgb[..., c]))
    for c in range(3):
        parts.append(channel_moments(hsv[..., c]))
    for c in range(3):
        counts = histogram(rgb[..., c], rgb_bins).astype(np.float32)
        parts.append(counts / max(counts.sum(), 1.0))
    parts.append(hue_histogram(hsv, hue_bins))
    return np.concatenate(parts).astype(np.float32)


def names(rgb_bins: int = 16, hue_bins: int = 18) -> list[str]:
    out = [f"colour_{ch}_{m}" for ch in RGB_CHANNELS for m in MOMENTS]
    out += [f"colour_{ch}_{m}" for ch in HSV_CHANNELS for m in MOMENTS]
    out += [f"colour_hist_{ch}_bin{i}" for ch in RGB_CHANNELS for i in range(rgb_bins)]
    out += [f"colour_huehist_bin{i}" for i in range(hue_bins)]
    return out


def describe(rgb_bins: int = 16, hue_bins: int = 18) -> dict[str, str]:
    """Human-readable computation notes keyed by name prefix (used in the feature dictionary)."""
    return {
        "colour_": "first four central moments (mean, std, skewness, excess kurtosis) of the channel over all pixels",
        "colour_hist_": f"normalised {rgb_bins}-bin histogram of the channel over [0,256)",
        "colour_huehist_": f"normalised {hue_bins}-bin histogram of OpenCV hue over [0,180)",
    }
