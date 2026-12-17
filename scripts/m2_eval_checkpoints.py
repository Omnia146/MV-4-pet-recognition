"""Re-evaluate every saved Milestone 2 checkpoint on VAL and TEST (used in the oral assessment / demo)."""

from __future__ import annotations

import torch

from cse480.config import CHECKPOINTS_DIR
from cse480.training import evaluate, load_checkpoint


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for ck in sorted(CHECKPOINTS_DIR.glob("m2_*_best.pt")) + sorted(CHECKPOINTS_DIR.glob("m2_*_tuned.pt")):
        model, cfg = load_checkpoint(ck, device)
        for split in ("val", "test"):
            m = evaluate(model, split, device=device)
            print(f"{ck.name:32s} {split:4s} acc {m['accuracy']:.4f} macro-F1 {m['macro_f1']:.4f}  {m['inference_ms_per_image']:.2f} ms/img")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
