"""Dataset download, fixed stratified splits, and image / trimap loading.

Split protocol
--------------
The official ``trainval`` list (3,680 images) is split once into TRAIN and VAL,
stratified by breed with a fixed seed. The official ``test`` list (3,669 images)
is TEST. The three index files live in ``splits/`` as ``<image_id> <label>`` lines
and every script reads them, so every experiment sees exactly the same images.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .config import ANNOTATIONS_DIR, DATA_DIR, IMAGES_DIR, SEED, SPLITS_DIR, TRIMAPS_DIR, VAL_FRACTION

SPLIT_NAMES = ("train", "val", "test")


def download() -> None:
    """Download Oxford-IIIT Pet (images + trimaps) through torchvision if missing."""
    from torchvision.datasets import OxfordIIITPet

    for split in ("trainval", "test"):
        OxfordIIITPet(root=str(DATA_DIR), split=split, target_types=["category", "segmentation"], download=True)


def read_official_list(name: str) -> tuple[list[str], np.ndarray]:
    """Read ``annotations/<name>.txt`` -> (image ids, zero-based breed labels)."""
    ids, labels = [], []
    with open(ANNOTATIONS_DIR / f"{name}.txt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            image_id, class_id, _species, _breed_id = line.split()
            ids.append(image_id)
            labels.append(int(class_id) - 1)
    return ids, np.asarray(labels, dtype=np.int64)


def make_splits(val_fraction: float = VAL_FRACTION, seed: int = SEED, force: bool = False) -> dict[str, int]:
    """Create ``splits/{train,val,test}.txt`` (stratified by breed). Returns the sizes."""
    if not force and all((SPLITS_DIR / f"{s}.txt").exists() for s in SPLIT_NAMES):
        return {s: len(load_split(s)[0]) for s in SPLIT_NAMES}

    trainval_ids, trainval_y = read_official_list("trainval")
    test_ids, test_y = read_official_list("test")

    train_idx, val_idx = stratified_split(trainval_y, val_fraction, seed)

    _write_split("train", [trainval_ids[i] for i in train_idx], trainval_y[train_idx])
    _write_split("val", [trainval_ids[i] for i in val_idx], trainval_y[val_idx])
    _write_split("test", test_ids, test_y)
    return {"train": len(train_idx), "val": len(val_idx), "test": len(test_ids)}


def stratified_split(labels: np.ndarray, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Per class, a seeded random ``val_fraction`` of the indices goes to VAL (rounded per class), the rest to TRAIN."""
    rng = np.random.default_rng(seed)
    train, val = [], []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        idx = idx[rng.permutation(len(idx))]
        n_val = int(round(val_fraction * len(idx)))
        val.append(idx[:n_val])
        train.append(idx[n_val:])
    return np.sort(np.concatenate(train)), np.sort(np.concatenate(val))


def _write_split(name: str, ids: list[str], labels: np.ndarray) -> None:
    with open(SPLITS_DIR / f"{name}.txt", "w", encoding="utf-8") as fh:
        for image_id, label in zip(ids, labels):
            fh.write(f"{image_id} {int(label)}\n")


def load_split(name: str) -> tuple[list[str], np.ndarray]:
    """Read a split index file -> (image ids, labels)."""
    ids, labels = [], []
    with open(SPLITS_DIR / f"{name}.txt", encoding="utf-8") as fh:
        for line in fh:
            image_id, label = line.split()
            ids.append(image_id)
            labels.append(int(label))
    return ids, np.asarray(labels, dtype=np.int64)


def class_names() -> list[str]:
    """Breed names ordered by label (derived from the image ids of the official list)."""
    ids, labels = read_official_list("trainval")
    names: dict[int, str] = {}
    for image_id, label in zip(ids, labels):
        names.setdefault(int(label), image_id.rsplit("_", 1)[0].replace("_", " "))
    return [names[i] for i in range(len(names))]


def image_path(image_id: str) -> Path:
    return IMAGES_DIR / f"{image_id}.jpg"


def trimap_path(image_id: str) -> Path:
    return TRIMAPS_DIR / f"{image_id}.png"


def load_image(image_id: str) -> np.ndarray:
    """Load an image as RGB uint8 (H, W, 3). A few dataset files are odd formats; cv2 handles them."""
    bgr = cv2.imread(str(image_path(image_id)), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(image_path(image_id))
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_trimap(image_id: str) -> np.ndarray:
    """Load a trimap as uint8 (H, W) with values 1 = pet, 2 = background, 3 = border."""
    tri = cv2.imread(str(trimap_path(image_id)), cv2.IMREAD_GRAYSCALE)
    if tri is None:
        raise FileNotFoundError(trimap_path(image_id))
    return tri
