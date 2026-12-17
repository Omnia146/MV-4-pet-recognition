"""Milestone 1, step 2: effect of each preprocessing step (Table 1.1 and its figures).

One change at a time from the baseline (no filter, no contrast step, no normalisation,
128x128). The descriptor (all handcrafted families, default parameters) and the
classifier (1-NN, Euclidean, TRAIN-standardised) stay fixed. The final configuration
is the one with the best VAL accuracy of the concatenated handcrafted features.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from cse480.config import NUM_CLASSES, SEED, seed_everything
from cse480.data import load_image, load_split
from cse480.descriptors.handcrafted import FAMILIES, HandcraftedParams
from cse480.knn import Standardiser, knn_predict
from cse480.metrics import accuracy
from cse480.pipeline import extract_handcrafted_split, save_json, save_table
from cse480.preprocessing import (
    PreprocessConfig,
    contrast_stretch,
    gaussian_filter,
    histogram_equalisation,
    intensity_normalise,
    mean_filter,
    median_filter,
    preprocessing_variants,
    resize,
)
from cse480 import viz

EXAMPLE_IDS = ("Abyssinian_1", "beagle_10", "pug_100", "Siamese_12")


def one_nn_val_accuracy(Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, yva: np.ndarray) -> tuple[float, float]:
    s = Standardiser().fit(Xtr)
    Ztr, Zva = s.transform(Xtr), s.transform(Xva)
    t0 = time.perf_counter()
    pred = knn_predict(Ztr, ytr, Zva, k=1, metric="euclidean", n_classes=NUM_CLASSES)
    dt = (time.perf_counter() - t0) / len(Zva)
    return accuracy(yva, pred), dt


def example_figures() -> None:
    """Example images and histograms before / after every preprocessing step."""
    ids = [i for i in EXAMPLE_IDS if _exists(i)][:3]
    base = [resize(load_image(i), 128) for i in ids]
    steps = {
        "mean3x3": lambda x: mean_filter(x, 3),
        "gaussian5x5": lambda x: gaussian_filter(x, 5, 1.0),
        "median3x3": lambda x: median_filter(x, 3),
        "equalise": histogram_equalisation,
        "stretch": contrast_stretch,
        "normalise": intensity_normalise,
    }
    for step, fn in steps.items():
        viz.before_after_histograms([(i, b, fn(b)) for i, b in zip(ids, base)], f"fig_1_pre_{step}", title=f"preprocessing: {step}")
    for size in (96, 64):
        viz.before_after_histograms(
            [(i, b, resize(load_image(i), size)) for i, b in zip(ids, base)], f"fig_1_pre_resize{size}", title=f"resize 128 -> {size}"
        )


def _exists(image_id: str) -> bool:
    from cse480.data import image_path

    return image_path(image_id).exists()


def main() -> None:
    seed_everything(SEED)
    params = HandcraftedParams()
    rows = []
    for label, cfg in preprocessing_variants():
        t0 = time.perf_counter()
        Xtr, ytr, t_tr = extract_handcrafted_split("train", cfg, params)
        Xva, yva, _ = extract_handcrafted_split("val", cfg, params)
        row = {"variant": label, "config": cfg.key(), "pipeline": cfg.describe(), "size": cfg.size}
        all_tr = np.concatenate([Xtr[f] for f in FAMILIES], axis=1)
        all_va = np.concatenate([Xva[f] for f in FAMILIES], axis=1)
        acc, t_pred = one_nn_val_accuracy(all_tr, ytr, all_va, yva)
        row["val_acc_1nn_handcrafted"] = acc
        row["n_features"] = all_tr.shape[1]
        for f in FAMILIES:
            row[f"val_acc_1nn_{f}"] = one_nn_val_accuracy(Xtr[f], ytr, Xva[f], yva)[0]
        row["preprocess_ms_per_image"] = 1000 * t_tr["preprocess"]
        row["extract_ms_per_image"] = 1000 * t_tr["handcrafted"]
        row["total_ms_per_image"] = 1000 * (t_tr["preprocess"] + t_tr["handcrafted"])
        row["predict_ms_per_image"] = 1000 * t_pred
        row["wall_seconds"] = time.perf_counter() - t0
        rows.append(row)
        print(f"{label:18s} acc={acc:.4f}  n={row['n_features']}  {row['total_ms_per_image']:.1f} ms/img")

    df = pd.DataFrame(rows)
    save_table(df, "table_1_1_preprocessing")
    viz.bar_accuracy(df["variant"].tolist(), df["val_acc_1nn_handcrafted"].tolist(), "fig_1_preprocessing_val_acc", title="1-NN VAL accuracy, one preprocessing change at a time")

    # final configuration: best single change over the baseline (greedy, VAL only)
    best = df.iloc[int(df["val_acc_1nn_handcrafted"].idxmax())]
    base = PreprocessConfig()
    key = best["config"]
    f, c, n, s = key.split("_")
    chosen = PreprocessConfig(f[2:], c[2:], n[2:] == "1", int(s[2:]))
    save_json({"variant": best["variant"], "config": chosen.to_dict(), "key": chosen.key(), "val_acc": float(best["val_acc_1nn_handcrafted"]), "baseline_val_acc": float(df.iloc[0]["val_acc_1nn_handcrafted"])}, "preprocessing_choice")
    print("chosen:", chosen, "baseline:", base)
    example_figures()


if __name__ == "__main__":
    main()
