"""Milestone 2: fine-tuning ImageNet classifiers with our own training / evaluation loops.

Three torchvision backbones share one recipe (augmentation, loss, optimiser, epoch budget,
early-stopping rule):

* ``resnet50``      (CNN)          - stem + layer1..layer4, 2048-d pooled feature
* ``swin_t``        (transformer)  - Swin-Tiny, 768-d pooled feature
* ``convnext_tiny`` (choice)       - ConvNeXt-Tiny, 768-d pooled feature

Each network is split into 5 "stages" (stem/patch-embed + 4 resolution stages) so the
``freeze_stages`` hyper-parameter means the same thing for all three: the number of
stages, counted from the input, whose weights stay at their ImageNet values. The
classifier head is always new: Dropout(p) -> Linear(feat, 37).
"""

from __future__ import annotations

import copy
import io
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .config import DATA_DIR, IMAGENET_MEAN, IMAGENET_STD, NUM_CLASSES, SEED
from .data import image_path, load_split
from .metrics import accuracy, confusion_matrix, macro_f1

CACHE_DIR = DATA_DIR / "cache_256"
MODEL_NAMES = ("resnet50", "swin_t", "convnext_tiny")


# ----------------------------------------------------------------------------- data


def build_image_cache(short_side: int = 256) -> Path:
    """Resize every image once so the shorter side is ``short_side`` (JPEG q95): faster loading."""
    import cv2

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ids = [i for s in ("train", "val", "test") for i in load_split(s)[0]]
    for image_id in ids:
        out = CACHE_DIR / f"{image_id}.jpg"
        if out.exists():
            continue
        bgr = cv2.imread(str(image_path(image_id)), cv2.IMREAD_COLOR)
        h, w = bgr.shape[:2]
        scale = short_side / min(h, w)
        if scale < 1:
            bgr = cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return CACHE_DIR


def train_transform(aug_strength: float = 1.0):
    from torchvision import transforms as T

    s = float(aug_strength)
    ops = [T.RandomResizedCrop(224, scale=(1.0 - 0.4 * s, 1.0), ratio=(3 / 4, 4 / 3)), T.RandomHorizontalFlip()]
    if s > 0:
        ops.append(T.ColorJitter(0.3 * s, 0.3 * s, 0.3 * s, 0.05 * s))
    ops += [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return T.Compose(ops)


def eval_transform():
    from torchvision import transforms as T

    return T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


class PetDataset(Dataset):
    def __init__(self, split: str, transform, use_cache: bool = True):
        self.ids, self.labels = load_split(split)
        self.transform = transform
        self.use_cache = use_cache and CACHE_DIR.exists()

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        from PIL import Image

        p = CACHE_DIR / f"{self.ids[i]}.jpg" if self.use_cache else image_path(self.ids[i])
        with Image.open(p) as im:
            img = im.convert("RGB")
        return self.transform(img), int(self.labels[i])


def make_loader(split: str, transform, batch_size: int, shuffle: bool, num_workers: int = 6) -> DataLoader:
    return DataLoader(PetDataset(split, transform), batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=True, persistent_workers=num_workers > 0, drop_last=shuffle)


# ----------------------------------------------------------------------------- models


def _stages(model: nn.Module, name: str) -> list[nn.Module]:
    if name == "resnet50":
        return [nn.Sequential(model.conv1, model.bn1), model.layer1, model.layer2, model.layer3, model.layer4]
    if name in ("swin_t", "convnext_tiny"):
        f = model.features  # [patch-embed, stage1, merge, stage2, merge, stage3, merge, stage4] for both
        return [f[0], f[1], nn.Sequential(f[2], f[3]), nn.Sequential(f[4], f[5]), nn.Sequential(f[6], f[7])]
    raise ValueError(name)


def build_model(name: str, num_classes: int = NUM_CLASSES, dropout: float = 0.2, freeze_stages: int = 2) -> nn.Module:
    import torchvision.models as tvm

    if name == "resnet50":
        m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
        feat = m.fc.in_features
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat, num_classes))
    elif name == "swin_t":
        m = tvm.swin_t(weights=tvm.Swin_T_Weights.IMAGENET1K_V1)
        feat = m.head.in_features
        m.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat, num_classes))
    elif name == "convnext_tiny":
        m = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        feat = m.classifier[2].in_features
        m.classifier[2] = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat, num_classes))
    else:
        raise ValueError(name)
    for p in m.parameters():
        p.requires_grad_(True)
    for stage in _stages(m, name)[:freeze_stages]:
        for p in stage.parameters():
            p.requires_grad_(False)
    return m


def model_stats(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return {"parameters": int(total), "trainable_parameters": int(trainable), "size_MB": round(buf.getbuffer().nbytes / 2**20, 2)}


def set_bn_eval(model: nn.Module, name: str, freeze_stages: int) -> None:
    """Frozen BatchNorm layers keep their running statistics (ResNet only)."""
    if name != "resnet50":
        return
    for stage in _stages(model, name)[:freeze_stages]:
        for mod in stage.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.eval()


# ----------------------------------------------------------------------------- training


@dataclass
class TrainConfig:
    model: str = "resnet50"
    lr: float = 3e-4
    weight_decay: float = 0.05
    batch_size: int = 32
    dropout: float = 0.2
    label_smoothing: float = 0.1
    aug_strength: float = 1.0
    freeze_stages: int = 2
    epochs: int = 12
    patience: int = 3
    warmup_epochs: int = 1
    seed: int = SEED
    num_workers: int = 6
    head_lr_mult: float = 10.0  # new head learns faster than the pretrained body

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TrainResult:
    config: TrainConfig
    history: dict = field(default_factory=dict)
    best_val_acc: float = 0.0
    best_epoch: int = 0
    epochs_run: int = 0
    train_seconds: float = 0.0
    stats: dict = field(default_factory=dict)
    checkpoint: str | None = None


def _param_groups(model: nn.Module, name: str, cfg: TrainConfig):
    head_names = {"resnet50": "fc", "swin_t": "head", "convnext_tiny": "classifier"}[name]
    head, body = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (head if n.startswith(head_names) else body).append(p)
    return [{"params": body, "lr": cfg.lr}, {"params": head, "lr": cfg.lr * cfg.head_lr_mult}]


def _lr_lambda(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: str = "cuda") -> tuple[np.ndarray, np.ndarray, float]:
    """Return (predictions, labels, seconds per image) for a loader (AMP, no grad)."""
    model.eval()
    preds, labels = [], []
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=device == "cuda"):
            out = model(x)
        preds.append(out.argmax(1).cpu().numpy())
        labels.append(y.numpy())
    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    p, l = np.concatenate(preds), np.concatenate(labels)
    return p, l, dt / len(p)


def evaluate(model: nn.Module, split: str, batch_size: int = 64, device: str = "cuda") -> dict:
    loader = make_loader(split, eval_transform(), batch_size, shuffle=False)
    p, y, t = predict(model, loader, device)
    return {"accuracy": accuracy(y, p), "macro_f1": macro_f1(y, p, NUM_CLASSES), "confusion": confusion_matrix(y, p, NUM_CLASSES), "inference_ms_per_image": 1000 * t, "predictions": p, "labels": y}


def train(cfg: TrainConfig, device: str = "cuda", checkpoint_path: Path | None = None, log=print) -> tuple[nn.Module, TrainResult]:
    """Fine-tune one classifier with early stopping on VAL accuracy; returns the best model."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    model = build_model(cfg.model, NUM_CLASSES, cfg.dropout, cfg.freeze_stages).to(device)
    stats = model_stats(model)
    train_loader = make_loader("train", train_transform(cfg.aug_strength), cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    val_loader = make_loader("val", eval_transform(), 64, shuffle=False, num_workers=cfg.num_workers)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimiser = torch.optim.AdamW(_param_groups(model, cfg.model, cfg), weight_decay=cfg.weight_decay)
    steps_per_epoch = len(train_loader)
    total = cfg.epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: _lr_lambda(s, cfg.warmup_epochs * steps_per_epoch, total))
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc, best_epoch, best_state, bad = -1.0, 0, None, 0
    t_start = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        set_bn_eval(model, cfg.model, cfg.freeze_stages)
        tot_loss, tot_correct, n = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimiser.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                out = model(x)
                loss = criterion(out, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimiser)
            scaler.update()
            scheduler.step()
            tot_loss += loss.item() * len(y)
            tot_correct += (out.argmax(1) == y).sum().item()
            n += len(y)
        # validation
        model.eval()
        v_loss, v_correct, v_n = 0.0, 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                    out = model(x)
                    loss = nn.functional.cross_entropy(out.float(), y)
                v_loss += loss.item() * len(y)
                v_correct += (out.argmax(1) == y).sum().item()
                v_n += len(y)
        val_acc = v_correct / v_n
        history["train_loss"].append(tot_loss / n)
        history["train_acc"].append(tot_correct / n)
        history["val_loss"].append(v_loss / v_n)
        history["val_acc"].append(val_acc)
        log(f"[{cfg.model}] epoch {epoch:2d}  train loss {tot_loss / n:.3f} acc {tot_correct / n:.3f} | val loss {v_loss / v_n:.3f} acc {val_acc:.4f}")
        if val_acc > best_acc:
            best_acc, best_epoch, bad = val_acc, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= cfg.patience:
                log(f"[{cfg.model}] early stop at epoch {epoch} (best {best_acc:.4f} @ {best_epoch})")
                break
    train_seconds = time.perf_counter() - t_start
    model.load_state_dict(best_state)
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": cfg.to_dict(), "state_dict": best_state, "best_val_acc": best_acc}, checkpoint_path)
    result = TrainResult(cfg, history, best_acc, best_epoch, len(history["val_acc"]), train_seconds, stats, str(checkpoint_path) if checkpoint_path else None)
    return model, result


def load_checkpoint(path: Path, device: str = "cuda") -> tuple[nn.Module, TrainConfig]:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = TrainConfig(**ck["config"])
    model = build_model(cfg.model, NUM_CLASSES, cfg.dropout, cfg.freeze_stages).to(device)
    model.load_state_dict(ck["state_dict"])
    return model, cfg
