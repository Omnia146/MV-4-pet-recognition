"""Milestone 1, step 6: assemble the cost table (Table 1.5) and the accuracy-vs-cost figure."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cse480 import viz
from cse480.config import hardware_description
from cse480.features_io import load_matrix, load_meta
from cse480.pipeline import load_json, save_json, save_table

METHODS = ("colour", "lbp", "glcm", "hog", "phog", "handcrafted", "backbone", "bovw", "all")


def matrix_mb(method: str) -> float:
    return sum(load_matrix(method, s)[0].nbytes for s in ("train", "val", "test")) / 2**20


def main() -> None:
    hw = hardware_description()
    rows = []
    hc = load_meta("handcrafted")
    for m in METHODS:
        meta = load_meta(m)
        if m in ("colour", "lbp", "glcm", "hog", "phog"):
            t = meta["seconds_per_image_family"]
        elif m == "handcrafted":
            t = hc["seconds_per_image"]["preprocess"] + hc["seconds_per_image"]["handcrafted"]
        elif m == "all":
            t = hc["seconds_per_image"]["preprocess"] + hc["seconds_per_image"]["handcrafted"] + load_meta("backbone")["seconds_per_image"] + load_meta("bovw")["seconds_per_image"]
        else:
            t = meta["seconds_per_image"]
        rows.append({"item": f"features: {m}", "n_features": meta["n_features"], "extraction_ms_per_image": 1000 * t, "feature_matrix_MB_all_splits": matrix_mb(m)})
    mr = pd.read_csv("results/tables/table_1_4_mrmr.csv")
    for _, r in mr.iterrows():
        rows.append({"item": f"mRMR k={int(r['k'])}", "n_features": int(r["k"]), "selection_seconds": r["selection_seconds"]})
    kt = pd.read_csv("results/tables/table_1_5_knn_prediction_time.csv")
    for (K, metric), g in kt.groupby(["K", "metric"]):
        rows.append({"item": f"K-NN K={K} {metric} (mean over feature sets)", "predict_ms_per_image": g["predict_ms_per_image"].mean()})
    df = pd.DataFrame(rows)
    df["hardware"] = f"{hw.get('cpu')} / {hw.get('gpu', 'no GPU')}"
    save_table(df, "table_1_5_cost")
    save_json(hw, "hardware")

    # accuracy vs cost (TEST accuracy of the tuned K-NN vs extraction + prediction ms per image)
    t12 = pd.read_csv("results/tables/table_1_2_feature_sets.csv")
    pts = []
    for _, r in t12.iterrows():
        ext = df[df["item"] == f"features: {r['feature_set']}"]["extraction_ms_per_image"].iloc[0]
        pred = kt[(kt["feature_set"] == r["feature_set"]) & (kt["K"] == r["knn_K"]) & (kt["metric"] == r["knn_metric"])]["predict_ms_per_image"].iloc[0]
        pts.append({"label": r["feature_set"], "x": ext + pred, "y": r["test_acc_knn"], "group": "M1 K-NN"})
    for _, r in mr.iterrows():
        ext = df[df["item"] == "features: all"]["extraction_ms_per_image"].iloc[0]
        pts.append({"label": f"mRMR k={int(r['k'])}", "x": ext, "y": r["test_acc_knn"], "group": "M1 mRMR + K-NN"})
    save_json(pts, "accuracy_vs_cost_m1")
    viz.scatter_accuracy_vs_cost(pts, "fig_1_accuracy_vs_cost", xlabel="ms per image (extraction + prediction)", title="Milestone 1: TEST accuracy vs cost")


if __name__ == "__main__":
    main()
