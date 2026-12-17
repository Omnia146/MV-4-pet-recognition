"""Milestone 2, step 4: Mask R-CNN instance segmentation (Table 2.3) and the IoU comparison with the semantic model."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from cse480 import instance as inst
from cse480 import segmentation as seg
from cse480 import viz
from cse480.config import CHECKPOINTS_DIR, SEED, seed_everything
from cse480.data import load_image, load_split, load_trimap
from cse480.pipeline import save_json, save_table

LRS = (0.01, 0.005)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union > 0 else 1.0


def main(n_compare: int = 500) -> None:
    seed_everything(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows, best = [], None
    for lr in LRS:
        cfg = inst.InstConfig(lr=lr)
        model, res = inst.train(cfg, device)
        rows.append({"model": "Mask R-CNN R50-FPN", "lr": lr, "epochs_budget": cfg.epochs, "best_epoch": res["best_epoch"], "epochs_run": res["epochs_run"], "val_mask_ap": res["best_val_mask_ap"], "train_seconds": res["train_seconds"]})
        viz.curves(res["history"], f"fig_2_inst_curves_lr{lr:g}", title=f"Mask R-CNN lr={lr:g}")
        if best is None or res["best_val_mask_ap"] > best[1]["best_val_mask_ap"]:
            best = (model, res)
        else:
            del model
        torch.cuda.empty_cache()
    model, res = best
    torch.save({"config": res["config"], "state_dict": model.state_dict()}, CHECKPOINTS_DIR / "m2_maskrcnn_best.pt")
    out = {}
    for split in ("val", "test"):
        loader = DataLoader(inst.InstanceDataset(split, False), batch_size=4, shuffle=False, num_workers=4, collate_fn=inst.collate)
        out[split] = inst.evaluate(model, loader, device)
    final = {"model": "Mask R-CNN R50-FPN (chosen)", "lr": res["config"]["lr"], "best_epoch": res["best_epoch"], "train_seconds": res["train_seconds"], **{f"val_{k}": v for k, v in out["val"].items()}, **{f"test_{k}": v for k, v in out["test"].items()}, **res["stats"], "border_merged_into_pet": inst.MERGE_BORDER}
    rows.append(final)
    save_table(pd.DataFrame(rows), "table_2_3_instance")
    save_json({"chosen": res["config"], "stats": res["stats"], "val": out["val"], "test": out["test"], "lrs_tried": list(LRS), "merge_border": inst.MERGE_BORDER}, "m2_instance_summary")
    print(final)

    # pet-class IoU: Mask R-CNN vs U-Net on the same TEST images
    unet = seg.build_model().to(device)
    unet.load_state_dict(torch.load(CHECKPOINTS_DIR / "m2_unet_best.pt", map_location=device, weights_only=False)["state_dict"])
    ids, _ = load_split("test")
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(ids), size=min(n_compare, len(ids)), replace=False)
    comp, examples = [], []
    for j, i in enumerate(pick):
        rgb = load_image(ids[i])
        gt = inst.pet_mask(load_trimap(ids[i]))
        m_inst, score = inst.predict_pet_mask(model, rgb, device)
        m_sem = seg.predict_mask(unet, rgb, device) == 0
        comp.append({"image": ids[i], "iou_maskrcnn": iou(m_inst, gt), "iou_unet": iou(m_sem, gt), "maskrcnn_top_score": score})
        if j < 5:
            examples += [(ids[i], rgb), ("GT pet", (gt * 255).astype(np.uint8)), (f"Mask R-CNN IoU {comp[-1]['iou_maskrcnn']:.2f}", (m_inst * 255).astype(np.uint8)), (f"U-Net IoU {comp[-1]['iou_unet']:.2f}", (m_sem * 255).astype(np.uint8))]
    df = pd.DataFrame(comp)
    save_table(df, "table_2_3b_pet_iou_comparison")
    save_json({"n_images": len(df), "mean_iou_maskrcnn": float(df["iou_maskrcnn"].mean()), "mean_iou_unet": float(df["iou_unet"].mean()), "median_iou_maskrcnn": float(df["iou_maskrcnn"].median()), "median_iou_unet": float(df["iou_unet"].median()), "maskrcnn_better_fraction": float((df["iou_maskrcnn"] > df["iou_unet"]).mean())}, "m2_pet_iou_comparison")
    viz.image_grid(examples, "fig_2_inst_vs_sem_examples", ncols=4, cmap="gray", title="pet mask: ground truth vs Mask R-CNN vs U-Net (TEST)")
    print(df[["iou_maskrcnn", "iou_unet"]].describe())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 500)
