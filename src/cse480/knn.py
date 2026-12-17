"""1-NN and K-NN from scratch with NumPy only (Milestone 1, section 7).

* Features are standardised with TRAIN mean / std (``Standardiser``).
* Distances are computed in a vectorised way for a chunk of query images against
  all TRAIN images at once (loop over chunks of queries, never over pairs).
* 1-NN: label of the closest TRAIN image under the Euclidean distance.
* K-NN: majority vote over the K nearest; ties are broken by the nearest neighbour
  among the tied labels.
"""

from __future__ import annotations

import numpy as np

METRICS = ("euclidean", "cosine")


class Standardiser:
    """z-score every column with statistics fitted on TRAIN only."""

    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "Standardiser":
        X = np.asarray(X, dtype=np.float32)
        self.mean = X.mean(axis=0)
        std = X.std(axis=0)
        std[std < 1e-8] = 1.0  # constant columns stay constant (zero) instead of blowing up
        self.std = std
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((np.asarray(X, dtype=np.float32) - self.mean) / self.std).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def euclidean_distances(Q: np.ndarray, X: np.ndarray) -> np.ndarray:
    """(n_q, n_x) Euclidean distances via ||q||^2 + ||x||^2 - 2 q.x (one matrix product)."""
    q2 = np.sum(Q * Q, axis=1, keepdims=True)
    x2 = np.sum(X * X, axis=1)[None, :]
    d2 = q2 + x2 - 2.0 * (Q @ X.T)
    return np.sqrt(np.maximum(d2, 0.0))


def cosine_distances(Q: np.ndarray, X: np.ndarray) -> np.ndarray:
    """(n_q, n_x) cosine distances 1 - cos(q, x)."""
    Qn = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-12)
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return 1.0 - Qn @ Xn.T


def pairwise_distances(Q: np.ndarray, X: np.ndarray, metric: str) -> np.ndarray:
    if metric == "euclidean":
        return euclidean_distances(Q, X)
    if metric == "cosine":
        return cosine_distances(Q, X)
    raise ValueError(metric)


def _vote(neigh_labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Majority vote per row of (n_q, K) labels sorted by distance; ties -> nearest neighbour's label."""
    n_q, k = neigh_labels.shape
    counts = np.zeros((n_q, n_classes), dtype=np.int64)
    rows = np.arange(n_q)
    for j in range(k):
        counts[rows, neigh_labels[:, j]] += 1
    first_pos = np.full((n_q, n_classes), k, dtype=np.int64)
    for j in range(k - 1, -1, -1):  # reverse so the earliest (nearest) position wins
        first_pos[rows, neigh_labels[:, j]] = j
    score = counts * (k + 1) - first_pos  # count dominates; lower first position breaks ties
    return np.argmax(score, axis=1)


def knn_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_query: np.ndarray,
    k: int = 1,
    metric: str = "euclidean",
    n_classes: int | None = None,
    chunk: int = 512,
) -> np.ndarray:
    """Predict labels of ``X_query`` from the ``k`` nearest TRAIN rows. ``k=1`` is 1-NN."""
    X_train = np.ascontiguousarray(X_train, dtype=np.float32)
    X_query = np.ascontiguousarray(X_query, dtype=np.float32)
    y_train = np.asarray(y_train)
    n_classes = n_classes or int(y_train.max()) + 1
    preds = np.empty(len(X_query), dtype=np.int64)
    for start in range(0, len(X_query), chunk):
        D = pairwise_distances(X_query[start : start + chunk], X_train, metric)
        if k == 1:
            preds[start : start + chunk] = y_train[np.argmin(D, axis=1)]
            continue
        part = np.argpartition(D, k - 1, axis=1)[:, :k]
        part_d = np.take_along_axis(D, part, axis=1)
        order = np.argsort(part_d, axis=1, kind="stable")
        idx = np.take_along_axis(part, order, axis=1)
        preds[start : start + chunk] = _vote(y_train[idx], n_classes)
    return preds


def one_nn_predict(X_train: np.ndarray, y_train: np.ndarray, X_query: np.ndarray, chunk: int = 512) -> np.ndarray:
    return knn_predict(X_train, y_train, X_query, k=1, metric="euclidean", chunk=chunk)
