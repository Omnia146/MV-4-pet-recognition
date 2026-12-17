"""Milestone 2, step 3: semantic segmentation of the trimap (Table 2.2 and figures)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from cse480 import segmentation as seg
from cse480 import viz
from cse480.config import CHECKPOINTS_DIR, SEED, seed_everything
from cse480.data import load_image, load_split, load_trimap
from cse480.pipeline import save_json, save_table

LRS = (1e-4, 3e-4, 1e-3)


def main() -> None:
    seed_everything(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows, best = [], None
    for lr in LRS:
        cfg = seg.SegConfig(lr=lr)
        model, res = seg.train(cfg, device)
        rows.append({"model": "U-Net ResNet-34", "lr": lr, "epochs_budget": cfg.epochs, "best_epoch": res["best_epoch"], "epochs_run": res["epochs_run"], "val_miou": res["best_val_miou"], "train_seconds": res["train_seconds"]})
        viz.curves({k: v for k, v in res["history"].items()}, f"fig_2_seg_curves_lr{lr:g}", title=f"U-Net lr={lr:g}")
        if best is None or res["best_val_miou"] > best[1]["best_val_miou"]:
            best = (model, res)
        else:
            del model
        torch.cuda.empty_cache()
    model, res = best
    torch.save({"config": res["config"], "state_dict": model.state_dict()}, CHECKPOINTS_DIR / "m2_unet_best.pt")
    out = {}
    for split in ("val", "test"):
        loader = DataLoader(seg.SegDataset(split, False), batch_size=32, shuffle=False, num_workers=4)
        m = seg.evaluate(model, loader, device)
        out[split] = {k: v for k, v in m.items() if k != "confusion"}
        np.save(f"results/tables/confusion_seg_{split}.npy", m["confusion"])
    final = {"model": "U-Net ResNet-34 (chosen)", "lr": res["config"]["lr"], "best_epoch": res["best_epoch"], "train_seconds": res["train_seconds"], **{f"val_{k}": v for k, v in out["val"].items()}, **{f"test_{k}": v for k, v in out["test"].items()}, **res["stats"]}
    rows.append(final)
    save_table(pd.DataFrame(rows), "table_2_2_semantic")
    save_json({"chosen": res["config"], "stats": res["stats"], "val": out["val"], "test": out["test"], "lrs_tried": list(LRS), "classes": list(seg.CLASSES)}, "m2_semantic_summary")
    print(final)

    # predictions next to ground truth
    ids, _ = load_split("test")
    items = []
    for image_id in ids[:6]:
        rgb = load_image(image_id)
        gt = seg.trimap_to_classes(load_trimap(image_id))
        pred = seg.predict_mask(model, rgb, device)
        items += [(image_id, rgb), ("ground truth", _colour(gt)), ("prediction", _colour(pred))]
    viz.image_grid(items, "fig_2_seg_predictions", ncols=3, title="U-Net: image, trimap ground truth, prediction (pet=green, bg=black, border=red)")


def _colour(cls: np.ndarray) -> np.ndarray:
    pal = np.array([[0, 180, 0], [0, 0, 0], [200, 0, 0]], dtype=np.uint8)
    return pal[cls]


if __name__ == "__main__":
    main()
