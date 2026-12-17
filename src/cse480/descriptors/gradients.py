"""Family C: gradients. HOG with block normalisation and a pooled low-dimensional HOG.

Gradients use centred differences [-1, 0, 1]. Orientation is unsigned (0-180 deg) and
each pixel votes its magnitude into the two nearest orientation bins (linear
interpolation across bins). Cell histograms are grouped into overlapping blocks of
``block x block`` cells (stride one cell) and L2-Hys normalised (L2, clip at 0.2, L2).

The cell size is tied to the image size (``size // cells_per_side``) so the feature
count stays the same for 128, 96 and 64 pixel images, which keeps Table 1.1 fair.

The pooled HOG averages the un-normalised cell histograms over a coarse grid
(default 4x4) and L2-normalises the result: 4*4*9 = 144 numbers.
"""

from __future__ import annotations

import numpy as np


def gradients(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (magnitude, unsigned angle in degrees [0, 180))."""
    g = np.asarray(gray, dtype=np.float32)
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gx[:, 0] = g[:, 1] - g[:, 0]
    gx[:, -1] = g[:, -1] - g[:, -2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    gy[0, :] = g[1, :] - g[0, :]
    gy[-1, :] = g[-1, :] - g[-2, :]
    mag = np.hypot(gx, gy)
    ang = np.degrees(np.arctan2(gy, gx)) % 180.0
    return mag, ang


def cell_histograms(mag: np.ndarray, ang: np.ndarray, cell: int, bins: int) -> np.ndarray:
    """(n_cells_y, n_cells_x, bins) orientation histograms with soft binning."""
    H, W = mag.shape
    ncy, ncx = H // cell, W // cell
    mag = mag[: ncy * cell, : ncx * cell]
    ang = ang[: ncy * cell, : ncx * cell]
    bin_width = 180.0 / bins
    b = ang / bin_width - 0.5  # bin centres at (k + 0.5) * width
    b0 = np.floor(b)
    frac = b - b0
    i0 = (b0.astype(np.int64)) % bins
    i1 = (i0 + 1) % bins
    w0 = mag * (1.0 - frac)
    w1 = mag * frac
    hist = np.zeros((ncy, ncx, bins), dtype=np.float32)
    for k in range(bins):
        contrib = np.where(i0 == k, w0, 0.0) + np.where(i1 == k, w1, 0.0)
        hist[:, :, k] = contrib.reshape(ncy, cell, ncx, cell).sum(axis=(1, 3))
    return hist


def hog_features(gray: np.ndarray, cells_per_side: int = 8, block: int = 2, bins: int = 9, clip: float = 0.2) -> np.ndarray:
    """HOG with L2-Hys block normalisation. Feature count = (c-b+1)^2 * b^2 * bins."""
    H, W = gray.shape
    cell = min(H, W) // cells_per_side
    mag, ang = gradients(gray)
    cells = cell_histograms(mag, ang, cell, bins)
    ncy, ncx, _ = cells.shape
    nby, nbx = ncy - block + 1, ncx - block + 1
    blocks = np.lib.stride_tricks.sliding_window_view(cells, (block, block, bins))[:, :, 0]  # (nby, nbx, block, block, bins)
    blocks = blocks.reshape(nby, nbx, -1).astype(np.float32)
    eps = 1e-6
    norm = np.sqrt(np.sum(blocks**2, axis=-1, keepdims=True) + eps**2)
    v = np.minimum(blocks / norm, clip)
    norm = np.sqrt(np.sum(v**2, axis=-1, keepdims=True) + eps**2)
    return (v / norm).ravel().astype(np.float32)


def hog_names(cells_per_side: int = 8, block: int = 2, bins: int = 9) -> list[str]:
    nb = cells_per_side - block + 1
    out = []
    for by in range(nb):
        for bx in range(nb):
            for cy in range(block):
                for cx in range(block):
                    out += [f"hog_block{by}{bx}_cell{cy}{cx}_bin{k}" for k in range(bins)]
    return out


def pooled_hog_features(gray: np.ndarray, cells_per_side: int = 8, bins: int = 9, pool: int = 4) -> np.ndarray:
    """Average-pool the cell histograms to a pool x pool grid and L2-normalise (pool*pool*bins values)."""
    H, W = gray.shape
    cell = min(H, W) // cells_per_side
    mag, ang = gradients(gray)
    cells = cell_histograms(mag, ang, cell, bins)
    ncy, ncx, _ = cells.shape
    fy, fx = ncy // pool, ncx // pool
    pooled = cells[: fy * pool, : fx * pool].reshape(pool, fy, pool, fx, bins).mean(axis=(1, 3))
    v = pooled.ravel().astype(np.float32)
    return v / np.sqrt(np.sum(v**2) + 1e-12)


def pooled_hog_names(cells_per_side: int = 8, bins: int = 9, pool: int = 4) -> list[str]:
    return [f"phog_cell{i}{j}_bin{k}" for i in range(pool) for j in range(pool) for k in range(bins)]


def hog_image(gray: np.ndarray, cells_per_side: int = 8, bins: int = 9, scale: int = 4) -> np.ndarray:
    """Render the cell histograms as little oriented strokes (for the report figures)."""
    H, W = gray.shape
    cell = min(H, W) // cells_per_side
    mag, ang = gradients(gray)
    cells = cell_histograms(mag, ang, cell, bins)
    cells = cells / (cells.max() + 1e-12)
    ncy, ncx, _ = cells.shape
    canvas = np.zeros((ncy * cell * scale, ncx * cell * scale), dtype=np.float32)
    r = cell * scale / 2.0
    for i in range(ncy):
        for j in range(ncx):
            cy, cx = (i + 0.5) * cell * scale, (j + 0.5) * cell * scale
            for k in range(bins):
                theta = np.deg2rad((k + 0.5) * 180.0 / bins)
                dx, dy = r * 0.9 * np.cos(theta), -r * 0.9 * np.sin(theta)
                n = int(2 * r)
                xs = np.linspace(cx - dx, cx + dx, n).astype(int)
                ys = np.linspace(cy - dy, cy + dy, n).astype(int)
                ok = (xs >= 0) & (xs < canvas.shape[1]) & (ys >= 0) & (ys < canvas.shape[0])
                canvas[ys[ok], xs[ok]] = np.maximum(canvas[ys[ok], xs[ok]], cells[i, j, k])
    return canvas


# ----------------------------------------------------------------------------- family API


def extract(gray: np.ndarray, **params) -> np.ndarray:
    return np.concatenate([hog_features(gray, **params.get("hog", {})), pooled_hog_features(gray, **params.get("phog", {}))])


def names(**params) -> list[str]:
    return hog_names(**params.get("hog", {})) + pooled_hog_names(**params.get("phog", {}))
