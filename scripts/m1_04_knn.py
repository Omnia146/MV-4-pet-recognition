"""Milestone 1, step 4: 1-NN and K-NN on every feature set (Tables 1.2, 1.3, part of 1.5).

Grid search on VAL over K in {3, 5, 9, 15} x {euclidean, cosine}; the chosen setting
(highest VAL accuracy; ties -> smaller K, then Euclidean) is evaluated once on TEST.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from cse480 import viz
from cse480.config import NUM_CLASSES, SEED, seed_everything
from cse480.data import class_names
from cse480.features_io import load_matrix
from cse480.knn import METRICS, Standardiser, knn_predict
from cse480.metrics import accuracy, confusion_matrix, macro_f1
from cse480.pipeline import save_json, save_table

FEATURE_SETS = ("colour", "lbp", "glcm", "hog", "phog", "handcrafted", "backbone", "bovw", "all")
KS = (3, 5, 9, 15)


def timed_predict(Ztr, ytr, Z, k, metric):
    t0 = time.perf_counter()
    p = knn_predict(Ztr, ytr, Z, k=k, metric=metric, n_classes=NUM_CLASSES)
    return p, (time.perf_counter() - t0) / len(Z)


def main() -> None:
    seed_everything(SEED)
    names = class_names()
    t12, t13, cost, curves_e, curves_c, choice = [], [], [], {}, {}, {}
    for fs in FEATURE_SETS:
        Xtr, ytr = load_matrix(fs, "train")
        Xva, yva = load_matrix(fs, "val")
        Xte, yte = load_matrix(fs, "test")
        s = Standardiser().fit(Xtr)
        Ztr, Zva, Zte = s.transform(Xtr), s.transform(Xva), s.transform(Xte)

        # 1-NN
        p_va, t_va = timed_predict(Ztr, ytr, Zva, 1, "euclidean")
        p_te, t_te = timed_predict(Ztr, ytr, Zte, 1, "euclidean")
        row = {"feature_set": fs, "n_features": Xtr.shape[1], "val_acc_1nn": accuracy(yva, p_va), "val_f1_1nn": macro_f1(yva, p_va, NUM_CLASSES), "test_acc_1nn": accuracy(yte, p_te), "test_f1_1nn": macro_f1(yte, p_te, NUM_CLASSES)}
        cost.append({"feature_set": fs, "classifier": "1-NN", "K": 1, "metric": "euclidean", "predict_ms_per_image": 1000 * t_te})
        np.save(f"results/tables/confusion_1nn_test_{fs}.npy", confusion_matrix(yte, p_te, NUM_CLASSES))
        viz.confusion(confusion_matrix(yte, p_te, NUM_CLASSES), names, f"fig_1_confusion_1nn_{fs}", title=f"1-NN on TEST, {fs} features (row-normalised)")

        # K-NN grid on VAL
        grid, curves_e[fs], curves_c[fs] = [], {}, {}
        for metric in METRICS:
            for k in KS:
                p, t = timed_predict(Ztr, ytr, Zva, k, metric)
                acc = accuracy(yva, p)
                grid.append({"feature_set": fs, "K": k, "metric": metric, "val_acc": acc, "val_f1": macro_f1(yva, p, NUM_CLASSES)})
                (curves_e if metric == "euclidean" else curves_c)[fs][k] = acc
                cost.append({"feature_set": fs, "classifier": "K-NN", "K": k, "metric": metric, "predict_ms_per_image": 1000 * t})
        g = pd.DataFrame(grid).sort_values(["val_acc", "K", "metric"], ascending=[False, True, True], kind="stable")
        best = g.iloc[0]
        bk, bm = int(best["K"]), str(best["metric"])
        p_te, _ = timed_predict(Ztr, ytr, Zte, bk, bm)
        p_va, _ = timed_predict(Ztr, ytr, Zva, bk, bm)
        for r in grid:
            r["chosen"] = r["K"] == bk and r["metric"] == bm
            r["test_acc"] = accuracy(yte, p_te) if r["chosen"] else np.nan
        t13 += grid
        choice[fs] = {"K": bk, "metric": bm, "val_acc": float(best["val_acc"])}
        row.update({"knn_K": bk, "knn_metric": bm, "val_acc_knn": accuracy(yva, p_va), "val_f1_knn": macro_f1(yva, p_va, NUM_CLASSES), "test_acc_knn": accuracy(yte, p_te), "test_f1_knn": macro_f1(yte, p_te, NUM_CLASSES)})
        t12.append(row)
        np.save(f"results/tables/confusion_knn_test_{fs}.npy", confusion_matrix(yte, p_te, NUM_CLASSES))
        viz.confusion(confusion_matrix(yte, p_te, NUM_CLASSES), names, f"fig_1_confusion_knn_{fs}", title=f"K-NN (K={bk}, {bm}) on TEST, {fs} features")
        print(f"{fs:12s} d={Xtr.shape[1]:5d}  1NN val={row['val_acc_1nn']:.4f} test={row['test_acc_1nn']:.4f} | KNN K={bk} {bm:9s} val={row['val_acc_knn']:.4f} test={row['test_acc_knn']:.4f}")

    save_table(pd.DataFrame(t12), "table_1_2_feature_sets")
    save_table(pd.DataFrame(t13), "table_1_3_knn_grid")
    save_table(pd.DataFrame(cost), "table_1_5_knn_prediction_time")
    save_json(choice, "knn_choice")
    viz.lines_vs_k(curves_e, "fig_1_val_acc_vs_K_euclidean", title="K-NN VAL accuracy vs K (Euclidean)")
    viz.lines_vs_k(curves_c, "fig_1_val_acc_vs_K_cosine", title="K-NN VAL accuracy vs K (cosine)")


if __name__ == "__main__":
    main()
