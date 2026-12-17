"""Family B: texture. Uniform LBP histograms and GLCM statistics, from scratch.

LBP
---
For each pixel, P neighbours are sampled on a circle of radius R with bilinear
interpolation and thresholded against the centre. Patterns with at most two 0/1
transitions around the circle are "uniform"; there are P*(P-1)+2 of them and every
non-uniform pattern falls into one extra bin, giving P*(P-1)+3 bins (59 for P=8).
The histogram is computed on the whole image and on every cell of a grid.

GLCM
----
Grey levels are quantised to ``levels``; for every (distance, angle) a symmetric,
normalised co-occurrence matrix is built with ``np.bincount`` and five statistics
are read off it: contrast, homogeneity, energy, correlation, entropy.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

# ----------------------------------------------------------------------------- LBP


@lru_cache(maxsize=None)
def uniform_lookup(P: int) -> np.ndarray:
    """Map every P-bit pattern to a bin: uniform patterns -> 0..P*(P-1)+1, others -> last bin."""
    n_uniform = P * (P - 1) + 2
    table = np.full(2**P, n_uniform, dtype=np.int64)
    next_id = 0
    for code in range(2**P):
        bits = [(code >> i) & 1 for i in range(P)]
        transitions = sum(bits[i] != bits[(i + 1) % P] for i in range(P))
        if transitions <= 2:
            table[code] = next_id
            next_id += 1
    assert next_id == n_uniform
    return table


def n_lbp_bins(P: int) -> int:
    return P * (P - 1) + 3


def lbp_codes(gray: np.ndarray, P: int = 8, R: float = 1.0) -> np.ndarray:
    """Raw LBP code image (same size as input, reflect-padded) using bilinear sampling."""
    g = np.asarray(gray, dtype=np.float32)
    pad = int(np.ceil(R)) + 1  # +1 because bilinear sampling reads floor(offset)+1
    padded = np.pad(g, pad, mode="reflect")
    H, W = g.shape
    codes = np.zeros((H, W), dtype=np.int64)
    for p in range(P):
        theta = 2.0 * np.pi * p / P
        dy, dx = -R * np.sin(theta), R * np.cos(theta)  # image row axis points down
        dy, dx = float(np.round(dy, 6)), float(np.round(dx, 6))
        y0, x0 = int(np.floor(dy)), int(np.floor(dx))
        fy, fx = dy - y0, dx - x0
        # the four integer offsets around (dy, dx), as slices of the padded image
        def shifted(oy: int, ox: int) -> np.ndarray:
            return padded[pad + oy : pad + oy + H, pad + ox : pad + ox + W]

        sample = (
            (1 - fy) * (1 - fx) * shifted(y0, x0)
            + (1 - fy) * fx * shifted(y0, x0 + 1)
            + fy * (1 - fx) * shifted(y0 + 1, x0)
            + fy * fx * shifted(y0 + 1, x0 + 1)
        )
        codes |= (sample >= g - 1e-6).astype(np.int64) << p
    return codes


def lbp_histogram(codes: np.ndarray, P: int = 8) -> np.ndarray:
    table = uniform_lookup(P)
    counts = np.bincount(table[codes.ravel()], minlength=n_lbp_bins(P)).astype(np.float32)
    return counts / max(counts.sum(), 1.0)


def lbp_features(gray: np.ndarray, P: int = 8, R: float = 1.0, grid: tuple[int, int] = (3, 3)) -> np.ndarray:
    """Full-image uniform LBP histogram followed by one histogram per grid cell."""
    codes = lbp_codes(gray, P, R)
    parts = [lbp_histogram(codes, P)]
    H, W = codes.shape
    gy, gx = grid
    ys = np.linspace(0, H, gy + 1, dtype=int)
    xs = np.linspace(0, W, gx + 1, dtype=int)
    for i in range(gy):
        for j in range(gx):
            parts.append(lbp_histogram(codes[ys[i] : ys[i + 1], xs[j] : xs[j + 1]], P))
    return np.concatenate(parts).astype(np.float32)


def lbp_names(P: int = 8, R: float = 1.0, grid: tuple[int, int] = (3, 3)) -> list[str]:
    nb = n_lbp_bins(P)
    out = [f"lbp_P{P}R{R:g}_full_bin{b}" for b in range(nb)]
    for i in range(grid[0]):
        for j in range(grid[1]):
            out += [f"lbp_P{P}R{R:g}_cell{i}{j}_bin{b}" for b in range(nb)]
    return out


# ----------------------------------------------------------------------------- GLCM

GLCM_STATS = ("contrast", "homogeneity", "energy", "correlation", "entropy")


def quantise(gray: np.ndarray, levels: int = 8) -> np.ndarray:
    return (np.asarray(gray, dtype=np.int64) * levels) // 256


def _offset(distance: int, angle: int) -> tuple[int, int]:
    """(dy, dx) for the usual GLCM angles; 0 deg = right, 90 deg = up."""
    return {
        0: (0, distance),
        45: (-distance, distance),
        90: (-distance, 0),
        135: (-distance, -distance),
    }[angle]


def glcm(q: np.ndarray, distance: int, angle: int, levels: int) -> np.ndarray:
    """Symmetric, normalised grey-level co-occurrence matrix (levels x levels)."""
    dy, dx = _offset(distance, angle)
    H, W = q.shape
    ys = slice(max(0, -dy), H - max(0, dy))
    xs = slice(max(0, -dx), W - max(0, dx))
    a = q[ys, xs]
    b = q[max(0, dy) : H - max(0, -dy), max(0, dx) : W - max(0, -dx)]
    idx = (a * levels + b).ravel()
    P = np.bincount(idx, minlength=levels * levels).reshape(levels, levels).astype(np.float64)
    P = P + P.T
    s = P.sum()
    return P / s if s > 0 else P


def glcm_statistics(P: np.ndarray) -> np.ndarray:
    levels = P.shape[0]
    i, j = np.meshgrid(np.arange(levels), np.arange(levels), indexing="ij")
    diff = (i - j).astype(np.float64)
    contrast = np.sum(P * diff**2)
    homogeneity = np.sum(P / (1.0 + diff**2))
    energy = np.sqrt(np.sum(P**2))
    mu_i = np.sum(i * P)
    mu_j = np.sum(j * P)
    sd_i = np.sqrt(np.sum(P * (i - mu_i) ** 2))
    sd_j = np.sqrt(np.sum(P * (j - mu_j) ** 2))
    if sd_i * sd_j < 1e-12:
        correlation = 1.0
    else:
        correlation = np.sum(P * (i - mu_i) * (j - mu_j)) / (sd_i * sd_j)
    nz = P[P > 0]
    entropy = -np.sum(nz * np.log2(nz))
    return np.array([contrast, homogeneity, energy, correlation, entropy], dtype=np.float32)


def glcm_features(
    gray: np.ndarray, levels: int = 8, distances: tuple[int, ...] = (1, 2), angles: tuple[int, ...] = (0, 45, 90, 135)
) -> np.ndarray:
    q = quantise(gray, levels)
    parts = [glcm_statistics(glcm(q, d, a, levels)) for d in distances for a in angles]
    return np.concatenate(parts).astype(np.float32)


def glcm_names(levels: int = 8, distances: tuple[int, ...] = (1, 2), angles: tuple[int, ...] = (0, 45, 90, 135)) -> list[str]:
    return [f"glcm_L{levels}_d{d}_a{a}_{s}" for d in distances for a in angles for s in GLCM_STATS]


# ----------------------------------------------------------------------------- family API


def extract(gray: np.ndarray, **params) -> np.ndarray:
    return np.concatenate([lbp_features(gray, **params.get("lbp", {})), glcm_features(gray, **params.get("glcm", {}))])


def names(**params) -> list[str]:
    return lbp_names(**params.get("lbp", {})) + glcm_names(**params.get("glcm", {}))
