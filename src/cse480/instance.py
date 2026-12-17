"""Milestone 2: instance segmentation with a COCO-pretrained Mask R-CNN (torchvision).

Targets are built from the trimap: the instance mask is the set of pixels labelled
``pet`` (trimap value 1). Border pixels (value 3) are NOT merged into the mask, so
that the instance target is exactly the semantic model's pet class and the two models
can be compared on the same definition. The box is the mask's bounding box and the
only class is ``pet`` (label 1; 0 is background).

The network is ``maskrcnn_resnet50_fpn`` with COCO weights; the box predictor and the
mask predictor are replaced by new 2-class heads. Images are fed at their original
resolution but the internal transform resizes to a 512-pixel shorter side to fit the
4 GB GPU. Training uses the built-in multi-task loss (RPN + box + mask).
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .config import SEED
from .data import load_image, load_split, load_trimap

MERGE_BORDER = False


def pet_mask(tri: np.ndarray) -> np.ndarray:
    m = tri == 1
    if MERGE_BORDER:
        m |= tri == 3
    return m


def mask_to_box(mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return None
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)


class InstanceDataset(Dataset):
    def __init__(self, split: str, train: bool):
        self.ids, _ = load_split(split)
        self.train = train

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        rgb = load_image(self.ids[i])
        mask = pet_mask(load_trimap(self.ids[i]))
        if self.train and np.random.rand() < 0.5:
            rgb, mask = rgb[:, ::-1], mask[:, ::-1]
        box = mask_to_box(mask)
        img = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
        if box is None:  # no pet pixels: an empty target (torchvision supports it)
            target = {"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.int64), "masks": torch.zeros((0,) + mask.shape, dtype=torch.uint8)}
        else:
            target = {"boxes": torch.from_numpy(box)[None], "labels": torch.ones((1,), dtype=torch.int64), "masks": torch.from_numpy(np.ascontiguousarray(mask)).to(torch.uint8)[None]}
        target["image_id"] = i
        return img, target


def collate(batch):
    return tuple(zip(*batch))


def build_model(min_size: int = 512, max_size: int = 683) -> nn.Module:
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

    m = maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.COCO_V1, min_size=min_size, max_size=max_size, trainable_backbone_layers=3)
    in_feat = m.roi_heads.box_predictor.cls_score.in_features
    m.roi_heads.box_predictor = FastRCNNPredictor(in_feat, 2)
    in_mask = m.roi_heads.mask_predictor.conv5_mask.in_channels
    m.roi_heads.mask_predictor = MaskRCNNPredictor(in_mask, 256, 2)
    return m


def model_stats(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"parameters": int(total), "trainable_parameters": int(trainable), "size_MB": round(total * 4 / 2**20, 2)}


@dataclass
class InstConfig:
    lr: float = 0.005
    momentum: float = 0.9
    weight_decay: float = 1e-4
    batch_size: int = 2
    epochs: int = 6
    patience: int = 2
    seed: int = SEED

    def to_dict(self):
        return asdict(self)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str = "cuda", score_thresh: float = 0.05) -> dict:
    """Box / mask AP at 0.5 and 0.5:0.95 with torchmetrics (COCO-style), plus inference time."""
    from torchmetrics.detection import MeanAveragePrecision

    metric = MeanAveragePrecision(iou_type=("bbox", "segm"), box_format="xyxy")
    model.eval()
    n = 0
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for imgs, targets in loader:
        imgs = [im.to(device) for im in imgs]
        with torch.autocast(device_type="cuda", enabled=device == "cuda"):
            outs = model(imgs)
        preds, gts = [], []
        for o, t in zip(outs, targets):
            keep = o["scores"] > score_thresh
            preds.append({"boxes": o["boxes"][keep].float().cpu(), "scores": o["scores"][keep].float().cpu(), "labels": o["labels"][keep].cpu(), "masks": (o["masks"][keep, 0] > 0.5).cpu()})
            gts.append({"boxes": t["boxes"].float(), "labels": t["labels"], "masks": t["masks"].bool()})
        metric.update(preds, gts)
        n += len(imgs)
    if device == "cuda":
        torch.cuda.synchronize()
    secs = time.perf_counter() - t0
    r = metric.compute()
    return {
        "box_ap50": float(r["bbox_map_50"]), "box_ap": float(r["bbox_map"]),
        "mask_ap50": float(r["segm_map_50"]), "mask_ap": float(r["segm_map"]),
        "inference_ms_per_image": 1000 * secs / n,
    }


def train(cfg: InstConfig, device: str = "cuda", log=print, max_train_images: int | None = None) -> tuple[nn.Module, dict]:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    model = build_model().to(device)
    ds = InstanceDataset("train", True)
    if max_train_images:
        ds.ids = ds.ids[:max_train_images]
    tl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, num_workers=4, collate_fn=collate, pin_memory=True, drop_last=True, persistent_workers=True)
    vl = DataLoader(InstanceDataset("val", False), batch_size=4, shuffle=False, num_workers=4, collate_fn=collate, persistent_workers=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    total_steps = cfg.epochs * len(tl)
    warm = min(500, len(tl))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total_steps - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    hist = {"train_loss": [], "val_mask_ap": [], "val_box_ap": []}
    best, best_state, best_epoch, bad = -1.0, None, 0, 0
    t0 = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for imgs, targets in tl:
            imgs = [im.to(device, non_blocking=True) for im in imgs]
            targets = [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in t.items()} for t in targets]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                losses = model(imgs, targets)
                loss = sum(losses.values())
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(imgs)
            n += len(imgs)
        m = evaluate(model, vl, device)
        hist["train_loss"].append(tot / n)
        hist["val_mask_ap"].append(m["mask_ap"])
        hist["val_box_ap"].append(m["box_ap"])
        log(f"[maskrcnn lr={cfg.lr}] epoch {epoch} loss {tot / n:.3f} | val box AP {m['box_ap']:.4f} AP50 {m['box_ap50']:.4f} mask AP {m['mask_ap']:.4f} AP50 {m['mask_ap50']:.4f}")
        if m["mask_ap"] > best:
            best, best_state, best_epoch, bad = m["mask_ap"], copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    secs = time.perf_counter() - t0
    model.load_state_dict(best_state)
    return model, {"config": cfg.to_dict(), "history": hist, "best_val_mask_ap": best, "best_epoch": best_epoch, "epochs_run": len(hist["train_loss"]), "train_seconds": secs, "stats": model_stats(model), "merge_border": MERGE_BORDER}


@torch.no_grad()
def predict_pet_mask(model: nn.Module, rgb: np.ndarray, device: str = "cuda", score_thresh: float = 0.5) -> tuple[np.ndarray, float]:
    """Union of predicted instance masks with score >= thresh (or the best one if none pass), and the top score."""
    img = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div(255.0).to(device)
    model.eval()
    with torch.autocast(device_type="cuda", enabled=device == "cuda"):
        o = model([img])[0]
    if len(o["scores"]) == 0:
        return np.zeros(rgb.shape[:2], dtype=bool), 0.0
    keep = o["scores"] >= score_thresh
    if keep.sum() == 0:
        keep = torch.zeros_like(keep)
        keep[0] = True
    masks = (o["masks"][keep, 0] > 0.5).any(0).cpu().numpy()
    return masks, float(o["scores"][0])
