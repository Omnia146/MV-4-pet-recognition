"""Paths, seeds and constants shared by every script."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
PET_DIR = DATA_DIR / "oxford-iiit-pet"
IMAGES_DIR = PET_DIR / "images"
ANNOTATIONS_DIR = PET_DIR / "annotations"
TRIMAPS_DIR = ANNOTATIONS_DIR / "trimaps"

SPLITS_DIR = ROOT / "splits"
FEATURES_DIR = ROOT / "features"
RESULTS_DIR = ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
CHECKPOINTS_DIR = ROOT / "checkpoints"

SEED = 42
NUM_CLASSES = 37
VAL_FRACTION = 0.2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

for _d in (SPLITS_DIR, FEATURES_DIR, TABLES_DIR, FIGURES_DIR, CHECKPOINTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int = SEED) -> None:
    """Fix every random source we use (Python, NumPy, and PyTorch if present)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def hardware_description() -> dict:
    """Describe the machine the experiments ran on (for Table 1.5 and the report)."""
    import platform

    cpu = platform.processor() or "unknown"
    if platform.system() == "Windows":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    info = {
        "cpu": cpu,
        "logical_cores": os.cpu_count(),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
    }
    try:
        import psutil  # optional

        info["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except ImportError:
        pass
    try:
        import torch

        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    except ImportError:
        pass
    return info
