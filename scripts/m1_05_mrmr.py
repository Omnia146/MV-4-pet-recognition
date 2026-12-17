"""Milestone 1, step 5: mRMR feature selection on ALL (Table 1.4 and its figure).

The selector is fitted on TRAIN (original, unstandardised values). For each k the
selected columns are fed (original values, then TRAIN standardisation inside the
classifier) to 1-NN and to the K-NN setting chosen for ALL in Table 1.3. k is chosen
on VAL; TEST is evaluated for every k only to fill the required table column.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from cse480 import viz
from cse480.config import NUM_CLASSES, SEED, seed_everything
from cse480.features_io import load_feature_dictionary, load_matrix
from cse480.knn import Standardiser, knn_predict
from cse480.metrics import accuracy, macro_f1
from cse480.pipeline import load_json, save_json, save_table
from cse480.selection import mrmr_info, run_mrmr

KS = (20, 50, 100)


def main() -> None:
    seed_everything(SEED)
    Xtr, ytr = load_matrix("all", "train")
    Xva, yva = load_matrix("all", "val")
    Xte, yte = load_matrix("all", "test")
    fd = load_feature_dictionary()
    names = [e["name"] for e in fd["features"]]
    family = {e["name"]: e["family"] for e in fd["features"]}
    method = {e["name"]: e["method"] for e in fd["features"]}
    knn_cfg = load_json("knn_choice")["all"]
    K, metric = knn_cfg["K"], knn_cfg["metric"]
    rows, selected_all, curve, impl = [], {}, {}, None
    for k in KS:
        cols, seconds, relevance, impl = run_mrmr(Xtr, ytr, names, k)
        s = Standardiser().fit(Xtr[:, cols])
        Ztr, Zva, Zte = s.transform(Xtr[:, cols]), s.transform(Xva[:, cols]), s.transform(Xte[:, cols])
        p1_va = knn_predict(Ztr, ytr, Zva, 1, "euclidean", NUM_CLASSES)
        p1_te = knn_predict(Ztr, ytr, Zte, 1, "euclidean", NUM_CLASSES)
        pk_va = knn_predict(Ztr, ytr, Zva, K, metric, NUM_CLASSES)
        pk_te = knn_predict(Ztr, ytr, Zte, K, metric, NUM_CLASSES)
        sel_names = [names[c] for c in cols]
        by_method = Counter(method[n] for n in sel_names)
        by_family = Counter(family[n] for n in sel_names)
        row = {
            "k": k, "selection_seconds": seconds,
            "val_acc_1nn": accuracy(yva, p1_va), "test_acc_1nn": accuracy(yte, p1_te),
            "knn_setting": f"K={K} {metric}", "val_acc_knn": accuracy(yva, pk_va), "val_f1_knn": macro_f1(yva, pk_va, NUM_CLASSES),
            "test_acc_knn": accuracy(yte, pk_te), "test_f1_knn": macro_f1(yte, pk_te, NUM_CLASSES),
            **{f"n_{m}": by_method.get(m, 0) for m in ("handcrafted", "backbone", "bovw")},
            **{f"n_{f}": by_family.get(f, 0) for f in ("colour", "lbp", "glcm", "hog", "phog")},
        }
        rows.append(row)
        curve[k] = row["val_acc_knn"]
        selected_all[k] = [{"rank": r + 1, "index": int(c), "name": names[c], "family": family[names[c]], "relevance_F": float(relevance.get(names[c], 0.0))} for r, c in enumerate(cols)]
        print(f"k={k:3d}  {seconds:6.1f}s  1NN val={row['val_acc_1nn']:.4f}  KNN val={row['val_acc_knn']:.4f} test={row['test_acc_knn']:.4f}  {dict(by_method)}")
    df = pd.DataFrame(rows)
    save_table(df, "table_1_4_mrmr")
    best_k = int(df.iloc[int(df["val_acc_knn"].idxmax())]["k"])
    save_json({"info": mrmr_info(), "implementation_used": impl, "chosen_k": best_k, "knn_setting": knn_cfg, "selected": selected_all}, "mrmr_selection")
    viz.lines_vs_k({"ALL + mRMR, K-NN": curve, "ALL + mRMR, 1-NN": {r["k"]: r["val_acc_1nn"] for r in rows}}, "fig_1_val_acc_vs_k_mrmr", xlabel="k selected features", title="VAL accuracy vs number of mRMR-selected features")


if __name__ == "__main__":
    main()
