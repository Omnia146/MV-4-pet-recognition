"""Method 2: frozen ImageNet-pretrained Vision Transformer as a feature extractor.

Network: DeiT-Small/16 (``timm`` name ``deit_small_patch16_224.fb_in1k``, Facebook
ImageNet-1k weights). Input 224x224 with ImageNet normalisation; the classification
head is removed (``num_classes=0``) so the forward pass returns the 384-dimensional
class-token embedding after the final LayerNorm. Nothing is trained.
"""

from __future__ import annotations

import time

import numpy as np

from .config import IMAGENET_MEAN, IMAGENET_STD

BACKBONE_NAME = "deit_small_patch16_224.fb_in1k"
EMBED_DIM = 384


def load_backbone(device: str = "cuda"):
    import timm
    import torch

    model = timm.create_model(BACKBONE_NAME, pretrained=True, num_classes=0)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def backbone_info(model) -> dict:
    n_params = sum(p.numel() for p in model.parameters())
    return {
        "network": "DeiT-Small/16 (Touvron et al. 2021)",
        "timm_name": BACKBONE_NAME,
        "weights": "timm fb_in1k (ImageNet-1k, distilled-free DeiT-S)",
        "input": "3x224x224, ImageNet mean/std",
        "output": f"{EMBED_DIM}-d class token after final LayerNorm (head removed)",
        "parameters": int(n_params),
        "trainable_parameters": 0,
    }


def _transform():
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class _ImageDataset:
    """Module-level (picklable for DataLoader workers on Windows): image id -> normalised 224x224 tensor."""

    def __init__(self, image_ids: list[str], load_fn):
        self.image_ids = image_ids
        self.load_fn = load_fn
        self.tf = _transform()

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, i):
        return self.tf(self.load_fn(self.image_ids[i]))


def extract_features(model, image_ids: list[str], load_fn, batch_size: int = 64, device: str = "cuda", num_workers: int = 4) -> tuple[np.ndarray, float]:
    """Return (n, 384) features and seconds per image (loading + forward, wall clock)."""
    import torch
    from torch.utils.data import DataLoader

    loader = DataLoader(_ImageDataset(image_ids, load_fn), batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=device == "cuda")
    feats = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                out = model(batch)
            feats.append(out.float().cpu().numpy())
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - t0
    return np.concatenate(feats).astype(np.float32), seconds / len(image_ids)
