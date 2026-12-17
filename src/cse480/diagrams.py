"""Block diagrams of every network used, drawn with matplotlib from the live PyTorch modules.

Each diagram lists the stages with their output shape and parameter count, coloured by
status: pretrained-frozen, pretrained-fine-tuned, or new (randomly initialised head).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from .config import FIGURES_DIR

COLOURS = {"frozen": "#9ecae1", "fine-tuned": "#fdae6b", "new": "#a1d99b", "frozen (all)": "#9ecae1"}


def _n(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def _status(m: nn.Module, new: bool = False) -> str:
    if new:
        return "new"
    ps = list(m.parameters())
    if not ps:
        return "fine-tuned"
    return "frozen" if all(not p.requires_grad for p in ps) else "fine-tuned"


def _shape_after(stages: list[tuple[str, nn.Module]], x: torch.Tensor, pre=None) -> list[tuple]:
    out = []
    with torch.no_grad():
        for name, m in stages:
            x = m(x)
            out.append(tuple(x.shape[1:]))
    return out


def draw(blocks: list[dict], title: str, name: str, input_shape: str, output_shape: str) -> str:
    """blocks: dicts with label, shape, params, status."""
    fig, ax = plt.subplots(figsize=(max(8, 1.7 * (len(blocks) + 2)), 3.2))
    ax.axis("off")
    x = 0.0
    w, h = 1.4, 1.2
    ax.text(x + 0.2, 1.9, f"input {input_shape}", fontsize=8, ha="left")
    for b in blocks:
        rect = patches.FancyBboxPatch((x, 0.4), w, h, boxstyle="round,pad=0.03", fc=COLOURS.get(b["status"], "#ddd"), ec="k", lw=0.8)
        ax.add_patch(rect)
        ax.text(x + w / 2, 0.4 + h * 0.72, b["label"], ha="center", va="center", fontsize=8, weight="bold")
        ax.text(x + w / 2, 0.4 + h * 0.45, b["shape"], ha="center", va="center", fontsize=7)
        ax.text(x + w / 2, 0.4 + h * 0.2, f"{b['params'] / 1e6:.2f} M, {b['status']}", ha="center", va="center", fontsize=6.5)
        x += w + 0.3
        if b is not blocks[-1]:
            ax.annotate("", xy=(x, 1.0), xytext=(x - 0.3, 1.0), arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.text(x - 0.3, 1.9, f"output {output_shape}", fontsize=8, ha="right")
    ax.set_xlim(-0.2, x)
    ax.set_ylim(0, 2.3)
    handles = [patches.Patch(fc=c, ec="k", label=k) for k, c in COLOURS.items() if k != "frozen (all)"]
    ax.legend(handles=handles, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.08))
    ax.set_title(f"{title}  (total {sum(b['params'] for b in blocks) / 1e6:.2f} M parameters)", fontsize=9)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def classifier_diagram(model: nn.Module, model_name: str, title: str, fig_name: str) -> str:
    from .training import _stages

    stages = _stages(model, model_name)
    labels = ["stem", "stage 1", "stage 2", "stage 3", "stage 4"]
    x = torch.zeros(1, 3, 224, 224)
    shapes = _shape_after(list(zip(labels, stages)), x)
    blocks = [{"label": l, "shape": "x".join(map(str, s)), "params": _n(m), "status": _status(m)} for l, s, m in zip(labels, shapes, stages)]
    if model_name == "resnet50":
        head = model.fc
    elif model_name == "swin_t":
        head = model.head
    else:
        head = model.classifier
    blocks.append({"label": "pool + norm", "shape": "feat", "params": _n(head) - _n(head[-1]) if isinstance(head, nn.Sequential) and len(head) > 1 else 0, "status": "fine-tuned"})
    new_head = head[-1] if isinstance(head, nn.Sequential) else head
    blocks.append({"label": "Dropout + Linear", "shape": "37", "params": _n(new_head), "status": "new"})
    return draw(blocks, title, fig_name, "3x224x224", "37 logits")


def backbone_diagram(model: nn.Module, fig_name: str = "fig_arch_backbone_deit_s") -> str:
    blocks = [
        {"label": "patch embed 16x16", "shape": "196x384", "params": _n(model.patch_embed), "status": "frozen"},
        {"label": "+ cls, pos emb", "shape": "197x384", "params": model.cls_token.numel() + model.pos_embed.numel(), "status": "frozen"},
    ]
    for i, blk in enumerate(model.blocks):
        if i in (0, len(model.blocks) - 1):
            blocks.append({"label": f"transformer block {i + 1}", "shape": "197x384", "params": _n(blk), "status": "frozen"})
        elif i == 1:
            blocks.append({"label": f"... blocks 2-{len(model.blocks) - 1} ...", "shape": "197x384", "params": sum(_n(b) for b in model.blocks[1:-1]), "status": "frozen"})
    blocks.append({"label": "LayerNorm + cls token", "shape": "384", "params": _n(model.norm), "status": "frozen"})
    return draw(blocks, "DeiT-Small/16 frozen backbone (Method 2)", fig_name, "3x224x224", "384-d vector")


def unet_diagram(model: nn.Module, fig_name: str = "fig_arch_unet_r34") -> str:
    enc = model.encoder
    stages = [("stem conv1+bn+relu", nn.Sequential(enc.conv1, enc.bn1, enc.relu)), ("pool + layer1", nn.Sequential(enc.maxpool, enc.layer1)), ("layer2", enc.layer2), ("layer3", enc.layer3), ("layer4", enc.layer4)]
    shapes = _shape_after(stages, torch.zeros(1, 3, 256, 256))
    blocks = [{"label": l, "shape": "x".join(map(str, s)), "params": _n(m), "status": "fine-tuned"} for (l, m), s in zip(stages, shapes)]
    blocks.append({"label": "U-Net decoder (5 up-blocks, skips)", "shape": "16x256x256", "params": _n(model.decoder), "status": "new"})
    blocks.append({"label": "seg head 3x3 conv", "shape": "3x256x256", "params": _n(model.segmentation_head), "status": "new"})
    return draw(blocks, "U-Net with ImageNet ResNet-34 encoder (semantic segmentation)", fig_name, "3x256x256", "3x256x256 class logits")


def maskrcnn_diagram(model: nn.Module, fig_name: str = "fig_arch_maskrcnn") -> str:
    body = model.backbone.body
    blocks = [
        {"label": "ResNet-50 stem+layer1", "shape": "256xH/4", "params": _n(body.conv1) + _n(body.bn1) + _n(body.layer1), "status": _status(nn.Sequential(body.conv1, body.layer1))},
        {"label": "layer2-4", "shape": "2048xH/32", "params": _n(body.layer2) + _n(body.layer3) + _n(body.layer4), "status": _status(body.layer4)},
        {"label": "FPN", "shape": "256 x 5 levels", "params": _n(model.backbone.fpn), "status": "fine-tuned"},
        {"label": "RPN", "shape": "proposals", "params": _n(model.rpn), "status": "fine-tuned"},
        {"label": "RoIAlign + box head", "shape": "1024", "params": _n(model.roi_heads.box_head), "status": "fine-tuned"},
        {"label": "box predictor (2 cls)", "shape": "2 + 8", "params": _n(model.roi_heads.box_predictor), "status": "new"},
        {"label": "mask head 4x conv", "shape": "256x14x14", "params": _n(model.roi_heads.mask_head), "status": "fine-tuned"},
        {"label": "mask predictor (2 cls)", "shape": "2x28x28", "params": _n(model.roi_heads.mask_predictor), "status": "new"},
    ]
    return draw(blocks, "Mask R-CNN R50-FPN, COCO-pretrained (instance segmentation)", fig_name, "3xHxW (shorter side 512)", "boxes, scores, 28x28 masks")
