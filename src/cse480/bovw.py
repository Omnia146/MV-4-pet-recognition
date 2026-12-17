"""Method 3: Bag of Visual Words with SIFT (Milestone 1, section 4).

* SIFT keypoints and descriptors with OpenCV (allowed) on the 224x224 grey image.
* Vocabulary: k-means on a subsample of TRAIN descriptors (at most ``max_per_image``
  strongest keypoints per image). Vocabulary size chosen on VAL from {100, 200, 500}.
* Encoding: every descriptor goes to its nearest word (own vectorised assignment) and
  the word histogram is L1-normalised.
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import SEED

_SIFT = None


def _sift():
    global _SIFT
    if _SIFT is None:
        _SIFT = cv2.SIFT_create()
    return _SIFT


def sift_descriptors(gray: np.ndarray, max_per_image: int | None = None) -> tuple[list, np.ndarray]:
    """Keypoints and (n, 128) float32 descriptors; keep the ``max_per_image`` strongest if asked."""
    kps, des = _sift().detectAndCompute(gray, None)
    if des is None or len(kps) == 0:
        return [], np.zeros((0, 128), dtype=np.float32)
    if max_per_image is not None and len(kps) > max_per_image:
        order = np.argsort([-kp.response for kp in kps])[:max_per_image]
        kps = [kps[i] for i in order]
        des = des[order]
    return kps, des.astype(np.float32)


def build_vocabulary(descriptors: np.ndarray, k: int, seed: int = SEED) -> np.ndarray:
    """k-means centres (k, 128) from stacked TRAIN descriptors."""
    from sklearn.cluster import MiniBatchKMeans

    km = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=4096, n_init=3, max_iter=200, reassignment_ratio=0.01)
    km.fit(descriptors)
    return km.cluster_centers_.astype(np.float32)


def nearest_words(des: np.ndarray, vocab: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """Index of the nearest vocabulary word for every descriptor (vectorised, chunked)."""
    v2 = np.sum(vocab * vocab, axis=1)[None, :]
    out = np.empty(len(des), dtype=np.int64)
    for s in range(0, len(des), chunk):
        d = des[s : s + chunk]
        d2 = np.sum(d * d, axis=1, keepdims=True)
        out[s : s + chunk] = np.argmin(d2 + v2 - 2.0 * d @ vocab.T, axis=1)
    return out


def encode(des: np.ndarray, vocab: np.ndarray) -> np.ndarray:
    """L1-normalised word histogram (k,) for one image; all-zero if the image has no keypoints."""
    k = len(vocab)
    if len(des) == 0:
        return np.zeros(k, dtype=np.float32)
    counts = np.bincount(nearest_words(des, vocab), minlength=k).astype(np.float32)
    return counts / counts.sum()


def names(k: int) -> list[str]:
    return [f"bovw_k{k}_word{i}" for i in range(k)]
