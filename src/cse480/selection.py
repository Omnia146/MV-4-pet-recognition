"""Feature selection with mRMR (Milestone 1, section 6).

Library: ``mrmr_selection`` (``mrmr.mrmr_classif``), version recorded at run time. With its
defaults the relevance of a feature is the ANOVA F-statistic between the feature and the
class label, the redundancy between two features is the absolute Pearson correlation,
and the greedy criterion is the *ratio* relevance / mean redundancy with the already
selected features (the "FCQ" variant). The selector is fitted on TRAIN only.

The library depends on scikit-learn's compiled extensions, which the Windows Application
Control policy on the team laptop refuses to load. ``run_mrmr`` therefore tries the
library first and otherwise runs ``mrmr_fcq``, a NumPy re-implementation of exactly the
same algorithm (same relevance, redundancy, floor, ratio and tie rules as mrmr_selection
0.2.8). The JSON summary records which implementation produced the result.
"""

from __future__ import annotations

import time

import numpy as np

FLOOR = 0.00001  # same constant as mrmr_selection


def library_available() -> tuple[bool, str]:
    try:
        from importlib.metadata import version

        import mrmr  # noqa: F401

        return True, version("mrmr_selection")
    except Exception as exc:  # noqa: BLE001  (ImportError or a blocked DLL inside sklearn)
        return False, f"{type(exc).__name__}: {str(exc)[:120]}"


def mrmr_info() -> dict:
    ok, detail = library_available()
    return {
        "package": "mrmr_selection",
        "version": detail if ok else "0.2.8 installed, not loadable on this machine",
        "function": "mrmr.mrmr_classif (defaults: relevance='f', redundancy='c', denominator='mean')",
        "relevance": "F-statistic (one-way ANOVA F-test between feature and class label)",
        "redundancy": "absolute Pearson correlation between features",
        "combination": "ratio: relevance / mean redundancy with already-selected features (FCQ)",
        "implementation_used": "library" if ok else "in-house NumPy re-implementation of the same FCQ algorithm (cse480.selection.mrmr_fcq)",
        "library_import_error": None if ok else detail,
    }


def f_statistic(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """One-way ANOVA F per column (identical to sklearn.feature_selection.f_classif)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    classes = np.unique(y)
    n, k = len(y), len(classes)
    grand = X.mean(axis=0)
    ss_between = np.zeros(X.shape[1])
    ss_within = np.zeros(X.shape[1])
    for c in classes:
        Xc = X[y == c]
        mc = Xc.mean(axis=0)
        ss_between += len(Xc) * (mc - grand) ** 2
        ss_within += ((Xc - mc) ** 2).sum(axis=0)
    ms_between = ss_between / (k - 1)
    ms_within = ss_within / (n - k)
    with np.errstate(divide="ignore", invalid="ignore"):
        F = ms_between / ms_within
    F[~np.isfinite(F)] = 0.0  # constant columns -> no relevance (the library drops NaN/0 relevance too)
    return F


def mrmr_fcq(X: np.ndarray, y: np.ndarray, K: int) -> tuple[list[int], np.ndarray]:
    """Greedy mRMR, F-statistic relevance / mean |Pearson| redundancy, as in mrmr_selection's mrmr_classif."""
    X = np.asarray(X, dtype=np.float64)
    relevance = f_statistic(X, y)
    candidates = np.where(np.nan_to_num(relevance) > 0)[0]  # the library keeps only relevance > 0
    K = min(K, len(candidates))
    # standardised columns -> Pearson correlation is a dot product / n
    mu = X[:, candidates].mean(axis=0)
    sd = X[:, candidates].std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = (X[:, candidates] - mu) / sd
    n = len(Z)
    rel = relevance[candidates]
    selected: list[int] = []
    not_selected = np.ones(len(candidates), dtype=bool)
    red = np.full((len(candidates), K), FLOOR)  # redundancy of every candidate with each selected feature
    for i in range(K):
        if i == 0:
            score = rel.copy()
        else:
            last = selected[-1]
            corr = np.abs(Z.T @ Z[:, last] / n)
            corr = np.nan_to_num(corr, nan=FLOOR)
            red[:, i - 1] = np.maximum(corr, FLOOR)
            denom = red[:, :i].mean(axis=1)
            denom = np.where(denom == 1.0, np.inf, denom)  # the library maps a mean redundancy of exactly 1 to +inf
            score = rel / denom
        score = np.where(not_selected, score, -np.inf)
        best = int(np.argmax(score))
        selected.append(best)
        not_selected[best] = False
    return [int(candidates[j]) for j in selected], relevance


def run_mrmr(X_train: np.ndarray, y_train: np.ndarray, names: list[str], k: int) -> tuple[list[int], float, dict, str]:
    """Return (selected column indices in selection order, seconds, {name: relevance}, implementation)."""
    ok, _ = library_available()
    t0 = time.perf_counter()
    if ok:
        import pandas as pd
        from mrmr import mrmr_classif

        df = pd.DataFrame(np.asarray(X_train, dtype=np.float32), columns=names)
        selected, relevance, _ = mrmr_classif(X=df, y=pd.Series(np.asarray(y_train)), K=k, return_scores=True, show_progress=False)
        seconds = time.perf_counter() - t0
        col_index = {n: i for i, n in enumerate(names)}
        return [col_index[n] for n in selected], seconds, {n: float(relevance[n]) for n in names if n in relevance.index}, "library"
    cols, relevance = mrmr_fcq(X_train, y_train, k)
    seconds = time.perf_counter() - t0
    return cols, seconds, {n: float(r) for n, r in zip(names, relevance)}, "in-house"
