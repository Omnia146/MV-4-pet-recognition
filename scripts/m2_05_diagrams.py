"""Draw the block diagram of every network used (frozen backbone, 3 classifiers, U-Net, Mask R-CNN)."""

from __future__ import annotations

import torch

from cse480 import diagrams, instance, segmentation
from cse480.backbone import load_backbone
from cse480.config import CHECKPOINTS_DIR
from cse480.pipeline import save_json
from cse480.training import MODEL_NAMES, build_model, load_checkpoint, model_stats

TITLES = {"resnet50": "ResNet-50 (CNN)", "swin_t": "Swin-Tiny (transformer)", "convnext_tiny": "ConvNeXt-Tiny (choice)"}


def main() -> None:
    info = {}
    bb = load_backbone("cpu")
    diagrams.backbone_diagram(bb)
    info["backbone"] = {"parameters": sum(p.numel() for p in bb.parameters()), "input": "3x224x224", "output": "384"}
    for name in MODEL_NAMES:
        ck = CHECKPOINTS_DIR / f"m2_{name}_best.pt"
        if ck.exists():
            model, cfg = load_checkpoint(ck, "cpu")
            freeze = cfg.freeze_stages
        else:
            model, freeze = build_model(name), 2
        diagrams.classifier_diagram(model, name, f"{TITLES[name]}, {freeze} frozen stage(s)", f"fig_arch_{name}")
        info[name] = {**model_stats(model), "freeze_stages": freeze, "input": "3x224x224", "output": "37"}
    unet = segmentation.build_model()
    diagrams.unet_diagram(unet)
    info["unet"] = {**segmentation.model_stats(unet), "input": "3x256x256", "output": "3x256x256"}
    mr = instance.build_model()
    diagrams.maskrcnn_diagram(mr)
    info["maskrcnn"] = {**instance.model_stats(mr), "input": "3xHxW, resized to shorter side 512", "output": "boxes, labels, scores, masks"}
    save_json(info, "architectures")
    print(info)


if __name__ == "__main__":
    main()
