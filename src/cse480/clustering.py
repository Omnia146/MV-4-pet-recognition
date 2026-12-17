"""k-means in NumPy (k-means++ seeding + Lloyd iterations), used for the BoVW vocabulary.

Written in-house so the pipeline does not depend on compiled scikit-learn extensions,
which the Windows Application Control policy on the team laptop refuses to load.
"""

from __future__ import annotations

import numpy as np


def _sq_dists(X: np.ndarray, C: np.ndarray, chunk: int = 8192) -> np.ndarray:
    """(n, k) squared Euclidean distances, chunked over rows."""
    c2 = np.sum(C * C, axis=1)[None, :]
    out = np.empty((len(X), len(C)), dtype=np.float32)
    for s in range(0, len(X), chunk):
        x = X[s : s + chunk]
        out[s : s + chunk] = np.maximum(np.sum(x * x, axis=1, keepdims=True) + c2 - 2.0 * x @ C.T, 0.0)
    return out


def kmeans_pp_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = len(X)
    centres = np.empty((k, X.shape[1]), dtype=np.float32)
    centres[0] = X[rng.integers(n)]
    d2 = _sq_dists(X, centres[:1])[:, 0]
    for i in range(1, k):
        probs = d2 / max(d2.sum(), 1e-12)
        idx = rng.choice(n, p=probs)
        centres[i] = X[idx]
        d2 = np.minimum(d2, _sq_dists(X, centres[i : i + 1])[:, 0])
    return centres


def kmeans(X: np.ndarray, k: int, n_init: int = 3, max_iter: int = 100, tol: float = 1e-4, seed: int = 0, sample: int | None = 200_000) -> tuple[np.ndarray, float]:
    """Return (centres (k, d) float32, inertia). ``sample`` rows at most are used for the Lloyd loop."""
    X = np.ascontiguousarray(X, dtype=np.float32)
    rng = np.random.default_rng(seed)
    if sample is not None and len(X) > sample:
        X = X[rng.choice(len(X), sample, replace=False)]
    best_c, best_inertia = None, np.inf
    for _ in range(n_init):
        C = kmeans_pp_init(X, k, rng)
        prev = np.inf
        for _ in range(max_iter):
            D = _sq_dists(X, C)
            assign = np.argmin(D, axis=1)
            inertia = float(D[np.arange(len(X)), assign].sum())
            counts = np.bincount(assign, minlength=k)
            sums = np.zeros_like(C)
            np.add.at(sums, assign, X)
            newC = C.copy()
            nz = counts > 0
            newC[nz] = sums[nz] / counts[nz, None]
            empty = np.where(~nz)[0]
            if len(empty):  # re-seed empty clusters on the farthest points
                far = np.argsort(-D[np.arange(len(X)), assign])[: len(empty)]
                newC[empty] = X[far]
            shift = float(np.sum((newC - C) ** 2))
            C = newC
            if prev - inertia < tol * max(inertia, 1e-12) and shift < 1e-6 * max(float(np.sum(C * C)), 1e-12):
                break
            prev = inertia
        if inertia < best_inertia:
            best_c, best_inertia = C.copy(), inertia
    return best_c, best_inertia
