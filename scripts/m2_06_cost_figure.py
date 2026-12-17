"""Milestone 2, step 6: accuracy versus cost for every configuration of both milestones."""

from __future__ import annotations

import pandas as pd

from cse480 import viz
from cse480.pipeline import load_json, save_json

NAMES = {"resnet50": "ResNet-50", "swin_t": "Swin-T", "convnext_tiny": "ConvNeXt-T"}


def main() -> None:
    pts = load_json("accuracy_vs_cost_m1")
    t21 = pd.read_csv("results/tables/table_2_1_classifiers.csv")
    for _, r in t21[t21["model"].isin(NAMES)].iterrows():
        pts.append({"label": NAMES[r["model"]], "x": float(r["inference_ms_per_image"]), "y": float(r["test_acc"]), "group": "M2 fine-tuned"})
    rs = load_json("m2_random_search_summary")
    pts.append({"label": f"{NAMES[rs['model']]} tuned", "x": float(rs["test"]["inference_ms_per_image"]), "y": float(rs["test"]["accuracy"]), "group": "M2 tuned"})
    save_json(pts, "accuracy_vs_cost_all")
    viz.scatter_accuracy_vs_cost(pts, "fig_2_accuracy_vs_cost_all", xlabel="inference ms per image (extraction + prediction)", title="Both milestones: TEST accuracy vs inference cost")


if __name__ == "__main__":
    main()
