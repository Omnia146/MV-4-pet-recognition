"""Feature selection with a library mRMR (Milestone 1, section 6).

We use ``mrmr_selection`` (``mrmr.mrmr_classif``). With its defaults the relevance of a
feature is the ANOVA F-statistic between the feature and the class label, the
redundancy between two features is the absolute Pearson correlation, and the greedy
criterion is the *ratio* relevance / mean redundancy with the already selected
features (the "FCQ" variant). The selector is fitted on TRAIN only.
"""

from __future__ import annotations

import time
from importlib.metadata import version

import numpy as np
import pandas as pd


def mrmr_info() -> dict:
    return {
        "package": "mrmr_selection",
        "version": version("mrmr_selection"),
        "function": "mrmr.mrmr_classif",
        "relevance": "F-statistic (ANOVA F-test between feature and class label)",
        "redundancy": "absolute Pearson correlation between features",
        "combination": "ratio: relevance / mean redundancy with already-selected features (FCQ)",
    }


def run_mrmr(X_train: np.ndarray, y_train: np.ndarray, names: list[str], k: int) -> tuple[list[int], float, pd.Series, pd.DataFrame]:
    """Return (selected column indices in selection order, seconds, relevance scores, redundancy matrix)."""
    from mrmr import mrmr_classif

    df = pd.DataFrame(np.asarray(X_train, dtype=np.float32), columns=names)
    y = pd.Series(np.asarray(y_train))
    t0 = time.perf_counter()
    selected, relevance, redundancy = mrmr_classif(X=df, y=y, K=k, return_scores=True, show_progress=False)
    seconds = time.perf_counter() - t0
    col_index = {n: i for i, n in enumerate(names)}
    return [col_index[n] for n in selected], seconds, relevance, redundancy
