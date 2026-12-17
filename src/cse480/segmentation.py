"""Milestone 2: semantic segmentation of the trimap (pet / background / border).

Model: U-Net with an ImageNet-pretrained ResNet-34 encoder (segmentation_models_pytorch).
Images and masks are resized to 256x256 (bilinear for images, nearest for masks).
Loss: pixel-wise cross-entropy. Learning rate and epochs are chosen on VAL mean IoU.

Class indices: 0 = pet (trimap 1), 1 = background (trimap 2), 2 = border (trimap 3).
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .config import IMAGENET_MEAN, IMAGENET_STD, SEED
from .data import load_image, load_split, load_trimap

CLASSES = ("pet", "background", "border")
SIZE = 256


def trimap_to_classes(tri: np.ndarray) -> np.ndarray:
    return (tri.astype(np.int64) - 1).clip(0, 2)


class SegDataset(Dataset):
    def __init__(self, split: str, train: bool, size: int = SIZE):
        self.ids, _ = load_split(split)
        self.train = train
        self.size = size
        self.mean = np.array(IMAGENET_MEAN, dtype=np.float32)
        self.std = np.array(IMAGENET_STD, dtype=np.float32)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img = cv2.resize(load_image(self.ids[i]), (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(trimap_to_classes(load_trimap(self.ids[i])).astype(np.uint8), (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        if self.train and np.random.rand() < 0.5:
            img, mask = img[:, ::-1], mask[:, ::-1]
        x = (img.astype(np.float32) / 255.0 - self.mean) / self.std
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))), torch.from_numpy(np.ascontiguousarray(mask)).long()


def build_model(encoder: str = "resnet34") -> nn.Module:
    import segmentation_models_pytorch as smp

    return smp.Unet(encoder_name=encoder, encoder_weights="imagenet", in_channels=3, classes=len(CLASSES))


def model_stats(model: nn.Module) -> dict:
    enc = sum(p.numel() for p in model.encoder.parameters())
    total = sum(p.numel() for p in model.parameters())
    return {"parameters": int(total), "encoder_parameters": int(enc), "decoder_and_head_parameters": int(total - enc), "size_MB": round(total * 4 / 2**20, 2)}


def seg_metrics(cm: np.ndarray) -> dict:
    tp = np.diag(cm).astype(np.float64)
    union = cm.sum(0) + cm.sum(1) - tp
    iou = tp / np.maximum(union, 1)
    return {"mean_iou": float(iou.mean()), **{f"iou_{c}": float(v) for c, v in zip(CLASSES, iou)}, "pixel_accuracy": float(tp.sum() / cm.sum())}


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str = "cuda") -> dict:
    model.eval()
    cm = np.zeros((3, 3), dtype=np.int64)
    n = 0
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=device == "cuda"):
            pred = model(x).argmax(1)
        idx = (y.to(device) * 3 + pred).view(-1)
        cm += torch.bincount(idx, minlength=9).view(3, 3).cpu().numpy()
        n += len(x)
    if device == "cuda":
        torch.cuda.synchronize()
    out = seg_metrics(cm)
    out["inference_ms_per_image"] = 1000 * (time.perf_counter() - t0) / n
    out["confusion"] = cm
    return out


@dataclass
class SegConfig:
    encoder: str = "resnet34"
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 16
    epochs: int = 15
    patience: int = 4
    seed: int = SEED

    def to_dict(self):
        return asdict(self)


def train(cfg: SegConfig, device: str = "cuda", log=print) -> tuple[nn.Module, dict]:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    model = build_model(cfg.encoder).to(device)
    tl = DataLoader(SegDataset("train", True), batch_size=cfg.batch_size, shuffle=True, num_workers=6, pin_memory=True, drop_last=True, persistent_workers=True)
    vl = DataLoader(SegDataset("val", False), batch_size=32, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs * len(tl))
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    crit = nn.CrossEntropyLoss()
    hist = {"train_loss": [], "val_loss": [], "val_miou": [], "val_pixacc": []}
    best, best_state, best_epoch, bad = -1.0, None, 0, 0
    t0 = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for x, y in tl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(x)
            n += len(x)
        model.eval()
        vloss, vn = 0.0, 0
        with torch.no_grad():
            for x, y in vl:
                x, y = x.to(device), y.to(device)
                with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                    vloss += crit(model(x).float(), y).item() * len(x)
                vn += len(x)
        m = evaluate(model, vl, device)
        hist["train_loss"].append(tot / n)
        hist["val_loss"].append(vloss / vn)
        hist["val_miou"].append(m["mean_iou"])
        hist["val_pixacc"].append(m["pixel_accuracy"])
        log(f"[unet lr={cfg.lr}] epoch {epoch:2d} train loss {tot / n:.3f} | val loss {vloss / vn:.3f} mIoU {m['mean_iou']:.4f} pixacc {m['pixel_accuracy']:.4f}")
        if m["mean_iou"] > best:
            best, best_state, best_epoch, bad = m["mean_iou"], copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    secs = time.perf_counter() - t0
    model.load_state_dict(best_state)
    return model, {"config": cfg.to_dict(), "history": hist, "best_val_miou": best, "best_epoch": best_epoch, "epochs_run": len(hist["val_miou"]), "train_seconds": secs, "stats": model_stats(model)}


@torch.no_grad()
def predict_mask(model: nn.Module, rgb: np.ndarray, device: str = "cuda") -> np.ndarray:
    """Class map at the original image resolution (nearest upsampling of the 256x256 prediction)."""
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    x = (cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0 - mean) / std
    t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None].to(device)
    model.eval()
    with torch.autocast(device_type="cuda", enabled=device == "cuda"):
        pred = model(t).argmax(1)[0].cpu().numpy().astype(np.uint8)
    return cv2.resize(pred, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
