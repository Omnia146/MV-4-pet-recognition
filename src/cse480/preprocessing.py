"""Preprocessing steps implemented from scratch (Milestone 1, section 1).

Allowed library help: image I/O, resizing, the convolution itself (``cv2.filter2D``),
colour conversion to greyscale / HSV, and histogram counting. The kernels, the
histogram-based mappings (equalisation, stretching), the median filter and the
intensity normalisation are our own code.

The pipeline order is fixed: resize -> filter -> contrast -> normalise. Resizing first
keeps every kernel at the same scale relative to the image content and makes the
later steps cheaper.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import cv2
import numpy as np

# ----------------------------------------------------------------------------- histograms


def histogram(channel: np.ndarray, bins: int = 256) -> np.ndarray:
    """Count intensity values of a uint8 channel into ``bins`` equal-width bins over [0, 256)."""
    flat = np.asarray(channel, dtype=np.int64).ravel()
    if bins == 256:
        return np.bincount(flat, minlength=256).astype(np.int64)
    idx = (flat * bins) // 256
    return np.bincount(idx, minlength=bins).astype(np.int64)


def cumulative_histogram(channel: np.ndarray) -> np.ndarray:
    return np.cumsum(histogram(channel, 256))


# ----------------------------------------------------------------------------- filters


def mean_kernel(size: int = 3) -> np.ndarray:
    if size % 2 == 0 or size < 1:
        raise ValueError("kernel size must be odd and positive")
    return np.full((size, size), 1.0 / (size * size), dtype=np.float32)


def gaussian_kernel(size: int = 5, sigma: float = 1.0) -> np.ndarray:
    if size % 2 == 0 or size < 1:
        raise ValueError("kernel size must be odd and positive")
    r = size // 2
    y, x = np.mgrid[-r : r + 1, -r : r + 1].astype(np.float64)
    k = np.exp(-(x**2 + y**2) / (2.0 * sigma**2))
    return (k / k.sum()).astype(np.float32)


def apply_kernel(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Convolve every channel with ``kernel`` (library convolution, reflect border), uint8 out."""
    out = cv2.filter2D(img, ddepth=-1, kernel=kernel, borderType=cv2.BORDER_REFLECT_101)
    return out.astype(np.uint8)


def mean_filter(img: np.ndarray, size: int = 3) -> np.ndarray:
    return apply_kernel(img, mean_kernel(size))


def gaussian_filter(img: np.ndarray, size: int = 5, sigma: float = 1.0) -> np.ndarray:
    return apply_kernel(img, gaussian_kernel(size, sigma))


def median_filter(img: np.ndarray, size: int = 3) -> np.ndarray:
    """Median filter via a sliding window (our own; no cv2.medianBlur)."""
    if size % 2 == 0 or size < 1:
        raise ValueError("kernel size must be odd and positive")
    r = size // 2
    squeeze = img.ndim == 2
    x = img[..., None] if squeeze else img
    padded = np.pad(x, ((r, r), (r, r), (0, 0)), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (size, size), axis=(0, 1))
    out = np.median(windows, axis=(-2, -1)).astype(np.uint8)
    return out[..., 0] if squeeze else out


# ----------------------------------------------------------------------------- contrast


def equalise_channel(channel: np.ndarray) -> np.ndarray:
    """Classic histogram equalisation of one uint8 channel using our own CDF mapping."""
    cdf = cumulative_histogram(channel)
    n = cdf[-1]
    cdf_min = cdf[cdf > 0][0]
    if n == cdf_min:  # constant image
        return channel.copy()
    lut = np.round((cdf - cdf_min) * 255.0 / (n - cdf_min)).astype(np.uint8)
    return lut[channel]


def histogram_equalisation(rgb: np.ndarray) -> np.ndarray:
    """Equalise the V channel of HSV so colours (hue, saturation) are untouched."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hsv[..., 2] = equalise_channel(hsv[..., 2])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def stretch_channel(channel: np.ndarray, low_pct: float = 2.0, high_pct: float = 98.0) -> np.ndarray:
    """Linear contrast stretch between two percentiles found from our own histogram."""
    cdf = cumulative_histogram(channel)
    n = cdf[-1]
    lo = int(np.searchsorted(cdf, low_pct / 100.0 * n, side="right"))  # smallest value with more than low% below
    hi = int(np.searchsorted(cdf, high_pct / 100.0 * n, side="left"))  # smallest value with at least high% at or below
    hi = min(hi, 255)
    if hi <= lo:
        return channel.copy()
    x = channel.astype(np.float32)
    out = (x - lo) * (255.0 / (hi - lo))
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def contrast_stretch(rgb: np.ndarray, low_pct: float = 2.0, high_pct: float = 98.0) -> np.ndarray:
    out = np.empty_like(rgb)
    for c in range(rgb.shape[-1]):
        out[..., c] = stretch_channel(rgb[..., c], low_pct, high_pct)
    return out


# ----------------------------------------------------------------------------- normalisation


def intensity_normalise(rgb: np.ndarray, clip_sigma: float = 3.0) -> np.ndarray:
    """Per-image z-score of all intensities, mapped back to uint8 with 0 -> 128 and ±clip_sigma -> 0/255.

    One mean and one std for the whole image (all channels) so that colour ratios are
    preserved; only brightness and contrast are standardised across images.
    """
    x = rgb.astype(np.float32)
    mean, std = x.mean(), x.std()
    if std < 1e-6:
        return np.full_like(rgb, 128)
    z = (x - mean) / std
    out = 128.0 + z * (127.5 / clip_sigma)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- resize / colour


def resize(rgb: np.ndarray, size: int) -> np.ndarray:
    """Resize to size x size (area interpolation, the right choice for shrinking)."""
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)


def to_gray(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def to_hsv(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)


# ----------------------------------------------------------------------------- pipeline


FILTERS = ("none", "mean", "gaussian", "median")
CONTRASTS = ("none", "equalise", "stretch")
SIZES = (128, 96, 64)


@dataclass(frozen=True)
class PreprocessConfig:
    filter: str = "none"
    contrast: str = "none"
    normalise: bool = False
    size: int = 128

    def key(self) -> str:
        return f"f-{self.filter}_c-{self.contrast}_n-{int(self.normalise)}_s-{self.size}"

    def describe(self) -> str:
        parts = [f"resize {self.size}x{self.size} (area)"]
        if self.filter != "none":
            parts.append({"mean": "mean 3x3", "gaussian": "gaussian 5x5 sigma 1", "median": "median 3x3"}[self.filter])
        if self.contrast != "none":
            parts.append({"equalise": "histogram equalisation (V)", "stretch": "contrast stretch 2-98%"}[self.contrast])
        if self.normalise:
            parts.append("per-image intensity normalisation")
        return " -> ".join(parts)

    def to_dict(self) -> dict:
        return asdict(self)


def preprocess(rgb: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """Apply the whole pipeline to one RGB uint8 image."""
    x = resize(rgb, cfg.size)
    if cfg.filter == "mean":
        x = mean_filter(x, 3)
    elif cfg.filter == "gaussian":
        x = gaussian_filter(x, 5, 1.0)
    elif cfg.filter == "median":
        x = median_filter(x, 3)
    elif cfg.filter != "none":
        raise ValueError(cfg.filter)
    if cfg.contrast == "equalise":
        x = histogram_equalisation(x)
    elif cfg.contrast == "stretch":
        x = contrast_stretch(x)
    elif cfg.contrast != "none":
        raise ValueError(cfg.contrast)
    if cfg.normalise:
        x = intensity_normalise(x)
    return x


def preprocessing_variants(base: PreprocessConfig | None = None) -> list[tuple[str, PreprocessConfig]]:
    """Baseline plus one-change-at-a-time variants (Table 1.1)."""
    base = base or PreprocessConfig()
    variants = [("baseline", base)]
    for f in FILTERS[1:]:
        variants.append((f"filter={f}", PreprocessConfig(f, base.contrast, base.normalise, base.size)))
    for c in CONTRASTS[1:]:
        variants.append((f"contrast={c}", PreprocessConfig(base.filter, c, base.normalise, base.size)))
    variants.append(("normalise=on", PreprocessConfig(base.filter, base.contrast, True, base.size)))
    for s in SIZES:
        if s != base.size:
            variants.append((f"size={s}", PreprocessConfig(base.filter, base.contrast, base.normalise, s)))
    return variants
