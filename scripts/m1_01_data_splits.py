"""Milestone 1, step 1: download the dataset and create the fixed stratified splits."""

from __future__ import annotations

import numpy as np

from cse480.config import NUM_CLASSES, SEED, seed_everything
from cse480.data import class_names, download, load_split, make_splits
from cse480.pipeline import save_json


def main() -> None:
    seed_everything(SEED)
    download()
    sizes = make_splits()
    names = class_names()
    per_class = {}
    for split in ("train", "val", "test"):
        _, y = load_split(split)
        per_class[split] = np.bincount(y, minlength=NUM_CLASSES).tolist()
    info = {"sizes": sizes, "seed": SEED, "val_fraction": 0.2, "class_names": names, "per_class_counts": per_class}
    save_json(info, "splits_info")
    print("split sizes:", sizes)
    print("min/max per class (train):", min(per_class["train"]), max(per_class["train"]))


if __name__ == "__main__":
    main()
