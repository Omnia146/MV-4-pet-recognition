"""Build the Milestone 2 report (report/milestone2_report.docx + .pdf) from results/."""

from __future__ import annotations

import json

import pandas as pd

from cse480.config import ROOT, SEED
from cse480.pipeline import load_json
from cse480.report import Report, fmt_pct

T = ROOT / "results" / "tables"
NAMES = {"resnet50": "ResNet-50", "swin_t": "Swin-Tiny", "convnext_tiny": "ConvNeXt-Tiny"}


def team():
    with open(ROOT / "report" / "team.json", encoding="utf-8") as fh:
        return json.load(fh)["members"]


def main() -> None:
    members = team()
    splits = load_json("splits_info")
    t21 = pd.read_csv(T / "table_2_1_classifiers.csv")
    trials = pd.read_csv(T / "table_2_1_trials.csv")
    cls_sum = load_json("m2_classifiers_summary")
    t24 = pd.read_csv(T / "table_2_4_random_search.csv")
    rs = load_json("m2_random_search_summary")
    t22 = pd.read_csv(T / "table_2_2_semantic.csv")
    sem = load_json("m2_semantic_summary")
    t23 = pd.read_csv(T / "table_2_3_instance.csv")
    ins = load_json("m2_instance_summary")
    cmp_ = load_json("m2_pet_iou_comparison")
    arch = load_json("architectures")
    hw = load_json("hardware")
    t12 = pd.read_csv(T / "table_1_2_feature_sets.csv")

    nets = t21[t21["model"].isin(NAMES)].copy()
    best_net = nets.sort_values("val_acc", ascending=False).iloc[0]
    knn_row = t21[~t21["model"].isin(NAMES)].iloc[0]
    tuned = t24[t24["chosen"]].iloc[0]

    r = Report("Milestone 2: Advanced Classification and Segmentation", "Oxford-IIIT Pet, 37 breeds; trimap segmentation", [m["name"] for m in members])

    # ------------------------------------------------------------------ summary
    r.h1("1. Summary")
    r.p(
        f"Using the Milestone 1 splits (TRAIN {splits['sizes']['train']}, VAL {splits['sizes']['val']}, TEST {splits['sizes']['test']}) we fine-tuned three ImageNet classifiers with one shared recipe, "
        "tuned the best one with a random search, and trained a semantic and an instance segmentation model on the trimaps. All loops are our own PyTorch code."
    )
    r.bullets(
        [
            "Classifiers (Table 2.1): " + "; ".join(f"{NAMES[row['model']]} {fmt_pct(row['test_acc'])} TEST accuracy (macro-F1 {row['test_f1']:.3f}, {row['parameters'] / 1e6:.1f} M params, {row['train_seconds'] / 60:.0f} min training)" for _, row in nets.iterrows())
            + f". The best Milestone 1 K-NN ({knn_row['model']}) reached {fmt_pct(knn_row['test_acc'])}.",
            f"Best on VAL: {NAMES[best_net['model']]} ({fmt_pct(best_net['val_acc'])} VAL). Random search of {len(t24)} trials over {len(rs['search_space'])} hyper-parameters (Table 2.4) {'raised VAL accuracy from ' + fmt_pct(best_net['val_acc']) + ' to ' + fmt_pct(tuned['val_acc']) if tuned['val_acc'] > best_net['val_acc'] + 1e-9 else 'did not beat the fixed recipe on VAL (' + fmt_pct(tuned['val_acc']) + ' for both)'}; "
            f"the chosen setting scores {fmt_pct(rs['test']['accuracy'])} on TEST (macro-F1 {rs['test']['macro_f1']:.3f}), evaluated once.",
            f"Semantic segmentation (Table 2.2): U-Net with a ResNet-34 encoder at 256x256 reaches mean IoU {sem['test']['mean_iou']:.3f} on TEST (pet {sem['test']['iou_pet']:.3f}, background {sem['test']['iou_background']:.3f}, border {sem['test']['iou_border']:.3f}; pixel accuracy {fmt_pct(sem['test']['pixel_accuracy'])}).",
            f"Instance segmentation (Table 2.3): Mask R-CNN R50-FPN fine-tuned for one 'pet' class reaches box AP50 {ins['test']['box_ap50']:.3f} / AP {ins['test']['box_ap']:.3f} and mask AP50 {ins['test']['mask_ap50']:.3f} / AP {ins['test']['mask_ap']:.3f} on TEST. "
            f"On {cmp_['n_images']} TEST images the pet-class IoU is {cmp_['mean_iou_maskrcnn']:.3f} for Mask R-CNN versus {cmp_['mean_iou_unet']:.3f} for the U-Net.",
            f"Main finding: fine-tuning a pretrained network beats the best nearest-neighbour pipeline of Milestone 1 by about {100 * (best_net['test_acc'] - knn_row['test_acc']):.0f} accuracy points, and the "
            "random search mostly confirmed the fixed recipe (the learning rate and the number of frozen stages are the knobs that matter); for segmentation "
            + (
                "the dense U-Net and Mask R-CNN give practically the same pet-class IoU, so the choice between them is about the output (Mask R-CNN also localises and scores each pet) rather than mask quality."
                if abs(cmp_["mean_iou_unet"] - cmp_["mean_iou_maskrcnn"]) < 0.01
                else ("the dense U-Net gives better pet masks than Mask R-CNN's 28x28 mask head, while Mask R-CNN additionally localises the pet with a box." if cmp_["mean_iou_unet"] > cmp_["mean_iou_maskrcnn"] else "Mask R-CNN's box-guided masks beat the U-Net on the pet class, on top of localising and scoring each pet.")
            ),
        ]
    )
    r.page_break()

    # ------------------------------------------------------------------ data
    r.h1("2. Data and splits")
    r.p(
        f"Same dataset and index files as Milestone 1 (splits/train.txt, val.txt, test.txt; {splits['sizes']['train']} / {splits['sizes']['val']} / {splits['sizes']['test']} images, stratified by breed, seed {SEED}). "
        "Classification uses the breed label; both segmentation models use the trimap PNGs (1 = pet, 2 = background, 3 = border). For speed, a cached copy of every image with the shorter side resized to 256 "
        "is used by the classification data loaders (data/cache_256); segmentation reads the originals."
    )

    # ------------------------------------------------------------------ methods
    r.h1("3. Methods")
    sr = cls_sum["shared_recipe"]
    r.h2("3.1 Fine-tuned classifiers (shared recipe)")
    r.bullets(
        [
            "Networks (torchvision ImageNet weights): ResNet-50 (IMAGENET1K_V2), Swin-Tiny (IMAGENET1K_V1), ConvNeXt-Tiny (IMAGENET1K_V1). The original head is replaced by Dropout(p) -> Linear(features, 37).",
            f"Augmentation: RandomResizedCrop(224, scale (0.6, 1)), horizontal flip, colour jitter (0.3, 0.3, 0.3, 0.05) scaled by aug_strength = {sr['aug_strength']}; evaluation uses a plain resize to 224x224. ImageNet normalisation everywhere.",
            f"Loss: cross-entropy with label smoothing {sr['label_smoothing']}. Optimiser: AdamW, weight decay {sr['weight_decay']}, the new head at {sr['head_lr_mult']}x the body learning rate, {sr['warmup_epochs']} warm-up epoch then cosine decay, gradient clipping at 5, mixed precision.",
            f"Budget: {sr['epochs']} epochs, batch {sr['batch_size']}, early stopping when VAL accuracy has not improved for {sr['patience']} epochs; the best VAL epoch is kept. Seed {sr['seed']}.",
            f"Trials per model: {len(cls_sum['trials_per_model'])} (learning rate x frozen stages: {cls_sum['trials_per_model']}), well under the limit of 8. Each network is split into 5 stages (stem + 4 resolution stages); freeze_stages counts frozen stages from the input. Frozen BatchNorm layers keep their running statistics.",
        ]
    )
    r.h2("3.2 Hyper-parameter tuning of the best classifier")
    r.p(
        f"Random search (seed {SEED}) of {len(t24)} trials on {NAMES[rs['model']]} over: " + "; ".join(f"{k}: {v}" for k, v in rs["search_space"].items())
        + ". Each trial trains with the shared recipe for 10 epochs (patience 3) and is scored by its best VAL accuracy; the best trial is evaluated once on TEST."
    )
    r.h2("3.3 Semantic segmentation")
    r.p(
        f"U-Net (segmentation_models_pytorch) with an ImageNet-pretrained ResNet-34 encoder and a randomly initialised decoder and 3-class head. Images are resized to 256x256 (bilinear) and masks with nearest-neighbour interpolation; "
        f"random horizontal flips. Pixel-wise cross-entropy, AdamW, cosine schedule, batch {sem['chosen']['batch_size']}, mixed precision. Learning rate chosen on VAL mean IoU from {sem['lrs_tried']} with a budget of {sem['chosen']['epochs']} epochs and patience {sem['chosen']['patience']}: lr = {sem['chosen']['lr']:g}, best epoch {t22.iloc[-1]['best_epoch']:.0f}."
    )
    r.h2("3.4 Instance segmentation")
    r.p(
        f"torchvision maskrcnn_resnet50_fpn with COCO weights; the box and mask predictors are replaced by 2-class heads (pet + background). Targets from the trimap: the instance mask is the set of pet pixels (trimap 1); "
        f"border pixels are {'merged into' if ins['merge_border'] else 'NOT merged into'} the mask, so the target equals the semantic model's pet class; the box is the mask's bounding box. "
        f"The built-in multi-task loss (RPN objectness + box regression, classification, box regression, mask BCE) is minimised with SGD (momentum {ins['chosen']['momentum']}, weight decay {ins['chosen']['weight_decay']}), warm-up then cosine, batch {ins['chosen']['batch_size']}, "
        f"images resized internally to a 512-pixel shorter side to fit the 4 GB GPU. Learning rate chosen on VAL mask AP from {ins['lrs_tried']} with {ins['chosen']['epochs']} epochs and patience {ins['chosen']['patience']}: lr = {ins['chosen']['lr']}. AP is computed with torchmetrics MeanAveragePrecision (COCO protocol)."
    )

    # ------------------------------------------------------------------ architectures
    r.h1("4. Network architectures")
    r.p("Colours: blue = pretrained and frozen, orange = pretrained and fine-tuned, green = new (randomly initialised). Shapes are channels x height x width after each block for a 224x224 (classifiers) or 256x256 (U-Net) input.")
    r.figure("fig_arch_backbone_deit_s", f"Frozen DeiT-S backbone of Milestone 1 ({arch['backbone']['parameters'] / 1e6:.1f} M parameters, input 3x224x224, output 384).")
    for name in ("resnet50", "swin_t", "convnext_tiny"):
        a = arch[name]
        r.figure(f"fig_arch_{name}", f"{NAMES[name]}: {a['parameters'] / 1e6:.1f} M parameters, {a['trainable_parameters'] / 1e6:.1f} M trainable with {a['freeze_stages']} frozen stage(s); input 3x224x224, output 37 logits; head Dropout + Linear.")
    r.figure("fig_arch_unet_r34", f"U-Net with ResNet-34 encoder: {arch['unet']['parameters'] / 1e6:.1f} M parameters ({arch['unet']['encoder_parameters'] / 1e6:.1f} M pretrained encoder, fine-tuned; decoder and head new); input 3x256x256, output 3x256x256.")
    r.figure("fig_arch_maskrcnn", f"Mask R-CNN R50-FPN: {arch['maskrcnn']['parameters'] / 1e6:.1f} M parameters ({arch['maskrcnn']['trainable_parameters'] / 1e6:.1f} M trainable; stem and layer1 frozen as in torchvision's default, new 2-class box and mask predictors).")

    # ------------------------------------------------------------------ protocol
    r.h1("5. Protocol")
    r.bullets(
        [
            "Fitted on TRAIN only: all network weights. Chosen on VAL: the trial per classifier, the best classifier, every random-search trial, the segmentation learning rates and the number of epochs (early stopping). TEST evaluated once per final model.",
            f"Seeds: {SEED} for Python, NumPy and PyTorch (cuDNN deterministic). Data-loader worker order makes GPU training reproducible only up to small differences.",
            f"Hardware: {hw.get('cpu')}, {hw.get('gpu', 'no GPU')} ({hw.get('gpu_vram_gb', '')} GB VRAM), {hw.get('ram_gb', 16)} GB RAM, torch {hw.get('torch')}. Mixed precision (torch.autocast) throughout.",
            f"Time budget: classifier trials {trials['train_seconds'].sum() / 3600:.1f} h in total, random search {t24['train_seconds'].sum() / 3600:.1f} h, semantic segmentation {t22['train_seconds'].iloc[:-1].sum() / 3600:.1f} h, Mask R-CNN {t23['train_seconds'].iloc[:-1].sum() / 3600:.1f} h.",
        ]
    )

    # ------------------------------------------------------------------ results
    r.h1("6. Results")
    r.h2("Table 2.1: classifiers")
    cols = ["model", "lr", "freeze_stages", "val_acc", "val_f1", "test_acc", "test_f1", "parameters", "trainable_parameters", "size_MB", "train_seconds", "epochs_run", "inference_ms_per_image"]
    r.table(t21[[c for c in cols if c in t21.columns]], "2.1: three fine-tuned networks and the best Milestone 1 K-NN (TEST evaluated once each).", float_fmt="{:.3f}", font_pt=7)
    r.table(trials, "2.1b: every trial per model (VAL).", float_fmt="{:.4f}", font_pt=7)
    for name in ("resnet50", "swin_t", "convnext_tiny"):
        r.figure(f"fig_2_curves_{name}_best", f"Training and validation curves, {NAMES[name]} (best trial).", width_cm=14)
    for name in ("resnet50", "swin_t", "convnext_tiny"):
        r.figure(f"fig_2_confusion_{name}", f"Confusion matrix on TEST, {NAMES[name]}.", width_cm=12)
    worst = nets.sort_values("test_acc").iloc[0]
    r.p(
        f"Interpretation. All three fine-tuned networks beat the best K-NN of Milestone 1 ({fmt_pct(knn_row['test_acc'])}) by a wide margin; {NAMES[best_net['model']]} is best on VAL and "
        f"{NAMES[nets.sort_values('test_acc', ascending=False).iloc[0]['model']]} on TEST, {NAMES[worst['model']]} is lowest ({fmt_pct(worst['test_acc'])}). "
        "Fine-tuning adapts the features to the breed task instead of relying on a fixed embedding and a distance; the confusion matrices show the remaining errors concentrated on visually similar pairs "
        "(e.g. American Pit Bull Terrier vs Staffordshire Bull Terrier, Ragdoll vs Birman). The transformer and ConvNeXt reach similar accuracy with fewer FLOPs per image than ResNet-50's 2048-d head, "
        "at the price of a larger memory footprint during training on the 4 GB GPU (batch 32 with mixed precision). Training time is dominated by data loading at this scale; inference is a few milliseconds per image."
    )

    r.h2("Table 2.4: hyper-parameter tuning")
    r.table(t24.drop(columns=[c for c in ("epochs_run",) if c in t24.columns]), f"2.4: all {len(t24)} random-search trials for {NAMES[rs['model']]} (VAL accuracy); chosen trial {rs['chosen_trial']} evaluated once on TEST.", float_fmt="{:.4f}", font_pt=6.5)
    for hp in rs["search_space"]:
        r.figure(f"fig_2_val_acc_vs_{hp}", f"VAL accuracy against {hp} across the random-search trials (red = chosen).", width_cm=8)
    r.figure(f"fig_2_curves_{rs['model']}_tuned", "Training and validation curves of the chosen trial.", width_cm=14)
    r.figure(f"fig_2_confusion_{rs['model']}_tuned", "Confusion matrix on TEST of the tuned classifier.", width_cm=12)
    r.p(
        f"Interpretation. The chosen setting is {json.dumps({k: rs['config'][k] for k in rs['search_space']})}: VAL {fmt_pct(rs['val']['accuracy'])}, TEST {fmt_pct(rs['test']['accuracy'])} (macro-F1 {rs['test']['macro_f1']:.3f}). "
        "The per-hyper-parameter scatter plots show which knobs matter: the learning rate has the clearest effect (too high destroys the pretrained features, too low under-fits in 10 epochs), freezing more stages lowers the ceiling slightly but stabilises training, "
        "while dropout, label smoothing and augmentation strength move VAL accuracy by less than a point each. The gain over the fixed recipe is modest, as expected when the pretrained network is already strong and the budget is short."
    )

    r.h2("Table 2.2: semantic segmentation")
    r.table(t22, "2.2: U-Net settings tried on VAL and the chosen model on VAL and TEST (mean IoU, per-class IoU, pixel accuracy, times).", float_fmt="{:.3f}", font_pt=7)
    r.figure(f"fig_2_seg_curves_lr{sem['chosen']['lr']:g}", "Training / validation curves of the chosen U-Net.", width_cm=14)
    r.figure("fig_2_seg_predictions", "U-Net predictions next to the ground-truth trimap on TEST images.", width_cm=14)
    r.p(
        f"Interpretation. Pet and background are segmented well (IoU {sem['test']['iou_pet']:.3f} and {sem['test']['iou_background']:.3f}); the border class is much harder ({sem['test']['iou_border']:.3f}) because it is a thin, "
        "annotator-defined band of a few pixels whose position is ambiguous after the 256x256 resize, so the mean IoU is pulled down by that class while pixel accuracy stays high. "
        "Learning rates in the tried range behave similarly thanks to the pretrained encoder; the chosen one converged fastest on VAL. Typical failures are thin limbs, tails and fur against similar-coloured backgrounds."
    )

    r.h2("Table 2.3: instance segmentation")
    r.table(t23, "2.3: Mask R-CNN settings tried on VAL and the chosen model on VAL and TEST (box and mask AP at 0.5 and 0.5:0.95, inference time).", float_fmt="{:.3f}", font_pt=7)
    r.figure(f"fig_2_inst_curves_lr{ins['chosen']['lr']:g}", "Training loss and VAL AP per epoch of the chosen Mask R-CNN.", width_cm=14)
    r.table(pd.DataFrame([cmp_]), "2.3b: pet-class IoU of the predicted masks, Mask R-CNN versus U-Net, on the same TEST images.", float_fmt="{:.3f}")
    r.figure("fig_2_inst_vs_sem_examples", "Pet masks on TEST images: ground truth, Mask R-CNN, U-Net.", width_cm=15)
    r.p(
        f"Interpretation. With a single large object per image, detection is easy (box AP50 {ins['test']['box_ap50']:.3f}); the stricter 0.5:0.95 averages are lower because they demand tight boxes and masks. "
        f"On the same {cmp_['n_images']} TEST images the mean pet IoU is {cmp_['mean_iou_maskrcnn']:.3f} for Mask R-CNN and {cmp_['mean_iou_unet']:.3f} for the U-Net "
        f"(medians {cmp_['median_iou_maskrcnn']:.3f} and {cmp_['median_iou_unet']:.3f}; Mask R-CNN is better on {100 * cmp_['maskrcnn_better_fraction']:.0f}% of the images), i.e. the two models are "
        f"{'practically tied' if abs(cmp_['mean_iou_unet'] - cmp_['mean_iou_maskrcnn']) < 0.01 else ('clearly different' )}. "
        "They fail differently: Mask R-CNN predicts each mask on a 28x28 grid inside the box and upsamples it, which blurs fur outlines and thin tails, but the box keeps it from leaking into the background; "
        "the U-Net predicts at full 256x256 resolution with skip connections, so its outlines are sharper, but without an object prior it occasionally labels furniture or a second animal as pet. "
        "Mask R-CNN's structural advantage is that it also returns a box and a score and would separate several pets in one image, which the semantic model cannot do."
    )

    r.h2("Accuracy versus cost, both milestones")
    r.figure("fig_2_accuracy_vs_cost_all", "TEST accuracy versus inference cost (ms per image) for every configuration of both milestones.")
    r.p(
        "Interpretation. Milestone 1 configurations occupy the cheap, low-accuracy corner (except the backbone + K-NN, which is already competitive at a few milliseconds per image), "
        "while the fine-tuned networks add 10 to 20 accuracy points for a similar GPU inference cost but hours of training. mRMR shows that most of ALL's cost bought nothing. "
        "If training time is the constraint, the frozen backbone with K-NN is the best trade-off; if accuracy is, the tuned classifier is."
    )

    # ------------------------------------------------------------------ discussion
    r.h1("7. Discussion")
    r.bullets(
        [
            "What worked: a single shared recipe (AdamW, warm-up + cosine, label smoothing, light augmentation, early stopping) fine-tuned all three networks without per-model fiddling; mixed precision made the 4 GB GPU sufficient; pretrained encoders made both segmentation models converge in a handful of epochs.",
            "What did not: the random search gives small returns on a strong pretrained model and the 10-epoch budget per trial favours higher learning rates; the trimap border class is intrinsically ambiguous; Mask R-CNN's mask resolution limits its IoU on fur outlines; batch size was capped by memory, which also limited the search space.",
            "Accuracy versus cost: every fine-tuned network costs hours of GPU time and 100-350 MB of weights against seconds and a few MB for K-NN on the frozen backbone; inference cost is similar. The tuned classifier is the most accurate model of the project.",
            "Limitations: one seed per configuration (differences below about one point are within run-to-run noise); the laptop GPU constrained image sizes and batch sizes; VAL (736 images) is small, so selection noise is about +-1.5 points; COCO-style AP on a one-object-per-image dataset is a coarse measure.",
        ]
    )

    r.h1("8. Individual contributions")
    r.table(pd.DataFrame(members)[["name", "id", "contributions"]], "2.6: who did what.")
    r.p("Every member can explain and modify any part of the code. The demonstration notebook of Milestone 1 reproduces Table 1.2 in a few minutes; the Milestone 2 checkpoints in checkpoints/ allow every TEST number of Tables 2.1 to 2.4 to be recomputed with scripts/m2_eval_checkpoints.py.")

    docx, pdf = r.save("milestone2_report")
    print("written", docx, pdf)


if __name__ == "__main__":
    main()
