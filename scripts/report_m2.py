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
        return json.load(fh)


def main() -> None:
    info = team()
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

    config = rs["config"]
    r = Report("Oxford-IIIT Pet Recognition", "Advanced Classification and Segmentation", "Milestone 2 Report", info, abstract=(
        "This report extends the breed recognition of Milestone 1 on the Oxford-IIIT Pet dataset with fine-tuned deep networks and pixel-level segmentation. Three ImageNet networks (ResNet-50, Swin-Tiny and ConvNeXt-Tiny) "
        f"were fine-tuned with one shared recipe, and the best was tuned with a random search of {len(t24)} trials. The tuned {NAMES[rs['model']]} reaches {fmt_pct(rs['test']['accuracy'])} test accuracy, against {fmt_pct(knn_row['test_acc'])} for the best nearest-neighbour "
        f"classifier of Milestone 1. For segmentation, a U-Net reaches a mean IoU of {sem['test']['mean_iou']:.3f} and a Mask R-CNN a mask AP of {ins['test']['mask_ap']:.3f}; on the same images both give practically equal pet masks "
        f"(IoU {cmp_['mean_iou_unet']:.3f} and {cmp_['mean_iou_maskrcnn']:.3f}). All training was done on one laptop GPU with 4 GB of memory."
    ))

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
            "random search mostly confirmed the fixed recipe (the learning rate is the only knob with a clear effect); for segmentation "
            + (
                "the dense U-Net and Mask R-CNN give practically the same pet-class IoU, so the choice between them is about the output (Mask R-CNN also localises and scores each pet) rather than mask quality."
                if abs(cmp_["mean_iou_unet"] - cmp_["mean_iou_maskrcnn"]) < 0.01
                else ("the dense U-Net gives better pet masks than Mask R-CNN's 28x28 mask head, while Mask R-CNN additionally localises the pet with a box." if cmp_["mean_iou_unet"] > cmp_["mean_iou_maskrcnn"] else "Mask R-CNN's box-guided masks beat the U-Net on the pet class, on top of localising and scoring each pet.")
            ),
        ]
    )
    r.repository("Code, results and both reports are available at")
    r.page_break()

    # ------------------------------------------------------------------ data
    r.h1("2. Data and splits")
    r.p(
        f"Same dataset [2] and index files as Milestone 1 (splits/train.txt, val.txt, test.txt; {splits['sizes']['train']} / {splits['sizes']['val']} / {splits['sizes']['test']} images, stratified by breed, seed {SEED}). "
        "Classification uses the breed label; both segmentation models use the trimap PNGs (1 = pet, 2 = background, 3 = border). For speed, a cached copy of every image with the shorter side resized to 256 "
        "is used by the classification data loaders (data/cache_256); segmentation reads the originals."
    )

    # ------------------------------------------------------------------ methods
    r.h1("3. Methods")
    sr = cls_sum["shared_recipe"]
    r.h2("3.1 Fine-tuned classifiers (shared recipe)")
    r.bullets(
        [
            "Networks (torchvision ImageNet weights): ResNet-50 [3] (IMAGENET1K_V2), Swin-Tiny [4] (IMAGENET1K_V1), ConvNeXt-Tiny [5] (IMAGENET1K_V1). The original head is replaced by Dropout(p) -> Linear(features, 37).",
            f"Augmentation: RandomResizedCrop(224, scale (0.6, 1)), horizontal flip, colour jitter (0.3, 0.3, 0.3, 0.05) scaled by aug_strength = {sr['aug_strength']}; evaluation uses a plain resize to 224x224. ImageNet normalisation everywhere.",
            f"Loss: cross-entropy with label smoothing {sr['label_smoothing']}. Optimiser: AdamW [6], weight decay {sr['weight_decay']}, the new head at {sr['head_lr_mult']}x the body learning rate, {sr['warmup_epochs']} warm-up epoch then cosine decay, gradient clipping at 5, mixed precision.",
            f"Budget: {sr['epochs']} epochs, batch {sr['batch_size']}, early stopping when VAL accuracy has not improved for {sr['patience']} epochs; the best VAL epoch is kept. Seed {sr['seed']}.",
            f"Trials per model: {len(cls_sum['trials_per_model'])} (learning rate / frozen stages: {', '.join(f"{v['lr']:g} / {v['freeze_stages']}" for v in cls_sum['trials_per_model'])}), well under the limit of 8. Each network is split into 5 stages (stem + 4 resolution stages); freeze_stages counts frozen stages from the input. Frozen BatchNorm layers keep their running statistics.",
        ]
    )
    r.h2("3.2 Hyper-parameter tuning of the best classifier")
    r.p(
        f"Random search [7] (seed {SEED}) of {len(t24)} trials on {NAMES[rs['model']]} over: " + "; ".join(f"{k} " + (f"one of {v[1]}" if v[0] == "choice" else f"{v[1]:g} to {v[2]:g} ({'log-uniform' if v[0] == 'loguniform' else v[0]})") for k, v in rs["search_space"].items())
        + ". Each trial trains with the shared recipe for 10 epochs (patience 3) and is scored by its best VAL accuracy; the best trial is evaluated once on TEST."
    )
    r.h2("3.3 Semantic segmentation")
    r.p(
        f"U-Net [8] (segmentation_models_pytorch) with an ImageNet-pretrained ResNet-34 encoder and a randomly initialised decoder and 3-class head. Images are resized to 256x256 (bilinear) and masks with nearest-neighbour interpolation; "
        f"random horizontal flips. Pixel-wise cross-entropy, AdamW, cosine schedule, batch {sem['chosen']['batch_size']}, mixed precision. Learning rate chosen on VAL mean IoU from {sem['lrs_tried']} with a budget of {sem['chosen']['epochs']} epochs and patience {sem['chosen']['patience']}: lr = {sem['chosen']['lr']:g}, best epoch {t22.iloc[-1]['best_epoch']:.0f}."
    )
    r.h2("3.4 Instance segmentation")
    r.p(
        f"Mask R-CNN [9] (torchvision maskrcnn_resnet50_fpn) with COCO [10] weights; the box and mask predictors are replaced by 2-class heads (pet + background). Targets from the trimap: the instance mask is the set of pet pixels (trimap 1); "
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
    r.h2("6.1 Classifiers (Table 2.1)")
    cols = ["model", "lr", "freeze_stages", "val_acc", "val_f1", "test_acc", "test_f1", "parameters", "trainable_parameters", "size_MB", "train_seconds", "epochs_run", "inference_ms_per_image"]
    whole = lambda v: "" if pd.isna(v) else f"{v:.0f}"  # noqa: E731
    million = lambda v: "" if pd.isna(v) or v == 0 else f"{v / 1e6:.1f}"  # noqa: E731
    sci = lambda v: "" if pd.isna(v) else f"{v:.1e}"  # noqa: E731
    show = t21[cols].copy()
    show["model"] = show["model"].replace(NAMES)
    show["lr"] = show["lr"].map(sci)
    for c in ("freeze_stages", "train_seconds", "epochs_run"):
        show[c] = show[c].map(whole)
    for c in ("parameters", "trainable_parameters"):
        show[c] = show[c].map(million)
    show["size_MB"] = show["size_MB"].map(whole)
    show.columns = ["model", "lr", "frozen", "VAL acc", "VAL F1", "TEST acc", "TEST F1", "params M", "train. M", "MB", "train s", "epochs", "ms/img"]
    r.table(show, "2.1: three fine-tuned networks and the best Milestone 1 K-NN (TEST evaluated once each).", float_fmt="{:.3f}", font_pt=7)
    r.table(trials.assign(model=trials["model"].replace(NAMES), train_seconds=trials["train_seconds"].map(whole)), "2.1b: every trial per model (VAL).", float_fmt="{:.4f}", font_pt=7, note="For all three networks the lower learning rate (1e-4) is at least as good as 3e-4 with the same number of frozen stages. Freezing two stages helps ConvNeXt-Tiny slightly, makes no difference for ResNet-50 and hurts Swin-Tiny slightly; it always shortens training.")
    curve_notes = {
        "resnet50": "VAL accuracy is already 90% after one epoch and climbs slowly to its best value at the last epoch, so a longer budget might add a little. The training loss stays above the VAL loss because only training uses label smoothing and augmentation.",
        "swin_t": "The behaviour is similar to ResNet-50: fast progress in the first two epochs, then small gains until epoch 11. Training accuracy approaches 100% while VAL stays near 97%, a small and stable generalisation gap.",
        "convnext_tiny": "ConvNeXt-Tiny converges fastest: it peaks at epoch 5 and early stopping ends the run at epoch 8. This is why it has the shortest training time of the three best trials.",
    }
    for name, note in curve_notes.items():
        r.figure(f"fig_2_curves_{name}_best", f"Training and validation curves, {NAMES[name]} (best trial).", width_cm=14, note=note)
    cm_notes = {
        "resnet50": "American Pit Bull Terrier is the weakest class (52% recall): 28 of its images are predicted as Staffordshire Bull Terrier and 14 as American Bulldog. Ragdoll predicted as Birman (18) is the next largest error.",
        "swin_t": "The same breeds are hard. American Pit Bull Terrier improves to 67% recall, while Ragdoll predicted as Birman (19) and Egyptian Mau predicted as Bengal (16) are the largest confusions.",
        "convnext_tiny": "This matrix has the fewest errors of the three (215 of 3,669). The pit bull / Staffordshire pair (25) and the Ragdoll / Birman pair (20) remain, which suggests the limit is the similarity of the breeds rather than the architecture.",
    }
    for name, note in cm_notes.items():
        r.figure(f"fig_2_confusion_{name}", f"Confusion matrix on TEST, {NAMES[name]}.", width_cm=12, note=note)
    worst = nets.sort_values("test_acc").iloc[0]
    r.p(
        f"Interpretation. All three fine-tuned networks beat the best K-NN of Milestone 1 ({fmt_pct(knn_row['test_acc'])}) by 3 to 4.5 accuracy points; {NAMES[best_net['model']]} is best on VAL and "
        f"{NAMES[nets.sort_values('test_acc', ascending=False).iloc[0]['model']]} on TEST, {NAMES[worst['model']]} is lowest ({fmt_pct(worst['test_acc'])}). "
        "Fine-tuning adapts the features to the breed task instead of relying on a fixed embedding and a distance; the confusion matrices show the remaining errors concentrated on visually similar pairs "
        "(e.g. American Pit Bull Terrier vs Staffordshire Bull Terrier, Ragdoll vs Birman). The differences between the three networks are small (about 1.3 points on TEST) and each was trained with one seed, so the ranking of ResNet-50 and Swin-Tiny in particular should not be over-read. "
        "All three are similar in size (24 to 28 M parameters); inference takes 3.5 to 5.1 ms per image, with ResNet-50 the fastest."
    )

    r.h2("6.2 Hyper-parameter tuning (Table 2.4)")
    show = t24.drop(columns=["epochs_run", "test_acc", "test_f1"]).copy()
    show["lr"] = show["lr"].map(sci)
    show["weight_decay"] = show["weight_decay"].map(sci)
    show["train_seconds"] = show["train_seconds"].map(whole)
    show["chosen"] = show["chosen"].map({True: "yes", False: ""})
    show.columns = ["trial", "lr", "w. decay", "batch", "dropout", "smooth.", "augm.", "frozen", "VAL acc", "best ep.", "train s", "chosen"]
    r.table(show, f"2.4: all {len(t24)} random-search trials for {NAMES[rs['model']]} (VAL accuracy). Chosen trial {rs['chosen_trial']}, evaluated once on TEST: accuracy {rs['test']['accuracy']:.4f}, macro-F1 {rs['test']['macro_f1']:.4f}.", float_fmt="{:.3f}", font_pt=7.5)
    hp_notes = {
        "lr": "This is the only plot with a clear trend: accuracy falls as the learning rate grows (rank correlation -0.89). The ten trials below 1e-4 average 97.1%, the five above 5e-4 only 93.1%.",
        "weight_decay": "No trend is visible over two orders of magnitude (rank correlation -0.08). The low points are the trials with a high learning rate, not a particular weight decay.",
        "batch_size": "The averages are 95.5% for batch 16 and 96.2% for batch 32. The difference is small compared with the spread inside each group, so batch size is not decisive here.",
        "dropout": "There is a moderate positive association (rank correlation 0.44), but the trials with little dropout also include several high learning rates, so it cannot be credited to dropout alone.",
        "label_smoothing": "Less smoothing is slightly better on average (96.7% without smoothing, 95.4% at 0.2). The effect is weak and partly mixed with the learning rate.",
        "aug_strength": "No relation is visible (rank correlation 0.02): the pretrained network does not need strong augmentation for this dataset within a 10-epoch budget.",
        "freeze_stages": "Good results occur for every number of frozen stages, including three. The lowest points come from high learning rates. Freezing three stages is therefore a cheap option with almost no loss.",
    }
    for hp, note in hp_notes.items():
        r.figure(f"fig_2_val_acc_vs_{hp}", f"VAL accuracy against {hp} across the random-search trials (red = chosen).", width_cm=8, note=note)
    r.figure(f"fig_2_curves_{rs['model']}_tuned", "Training and validation curves of the chosen trial.", width_cm=14, note="The low learning rate starts more slowly but passes 95% VAL accuracy in the second epoch and peaks at epoch 8. Without label smoothing the training loss goes almost to zero, and the VAL loss stays flat instead of rising, so there is no harmful over-fitting.")
    r.figure(f"fig_2_confusion_{rs['model']}_tuned", "Confusion matrix on TEST of the tuned classifier.", width_cm=12, note="The tuned model makes 212 errors against 215 before tuning, a difference of three images. The hard pairs are unchanged (pit bull predicted as Staffordshire 23, Ragdoll as Birman 16), so tuning did not solve the fine-grained confusions.")
    r.p(
        f"Interpretation. The chosen setting is {', '.join(f'{k} = {config[k]:.3g}' for k in rs['search_space'])}: VAL {fmt_pct(rs['val']['accuracy'])}, TEST {fmt_pct(rs['test']['accuracy'])} (macro-F1 {rs['test']['macro_f1']:.3f}). "
        "The per-hyper-parameter scatter plots show which knobs matter: the learning rate dominates (too high a value damages the pretrained features), and no other hyper-parameter has a clear effect of its own. "
        "The best trial only equals the fixed recipe on VAL and is three TEST images better, which is within noise: 30 trials confirmed the recipe rather than improving it, as expected when the pretrained network is already strong."
    )

    r.h2("6.3 Semantic segmentation (Table 2.2)")
    tried = t22[t22["val_miou"].notna()]
    r.table(pd.DataFrame({"learning rate": tried["lr"].map(sci), "epoch budget": tried["epochs_budget"].map(whole), "best epoch": tried["best_epoch"].map(whole), "VAL mean IoU": tried["val_miou"], "training s": tried["train_seconds"].map(whole)}), "2.2a: U-Net settings tried on VAL.", float_fmt="{:.4f}", font_pt=8)
    metrics = {"mean IoU": "mean_iou", "IoU pet": "iou_pet", "IoU background": "iou_background", "IoU border": "iou_border", "pixel accuracy": "pixel_accuracy", "inference ms/image": "inference_ms_per_image"}
    r.table(pd.DataFrame([{"metric": k, "VAL": sem["val"][v], "TEST": sem["test"][v]} for k, v in metrics.items()]), f"2.2b: the chosen U-Net (lr {sem['chosen']['lr']:g}, {sem['stats']['parameters'] / 1e6:.1f} M parameters, {sem['stats']['size_MB']:.0f} MB) on VAL and TEST.", float_fmt="{:.3f}", font_pt=8)
    r.figure(f"fig_2_seg_curves_lr{sem['chosen']['lr']:g}", "Training / validation curves of the chosen U-Net.", width_cm=14, note="VAL mean IoU rises until about epoch 11 and then stays flat, while the training loss keeps falling and the VAL loss stops improving after epoch 9. This is the start of mild over-fitting, so more epochs would not help.")
    r.figure("fig_2_seg_predictions", "U-Net predictions next to the ground-truth trimap on TEST images.", width_cm=14, note="Body shapes and borders are reproduced well for clearly visible cats. The errors appear on a thin tail, which is predicted mostly as border (Abyssinian_204), and in the last example, where the cat lies next to a white toy animal and the U-Net labels part of the surroundings as pet.")
    r.p(
        f"Interpretation. Pet and background are segmented well (IoU {sem['test']['iou_pet']:.3f} and {sem['test']['iou_background']:.3f}); the border class is much harder ({sem['test']['iou_border']:.3f}) because it is a thin, "
        "annotator-defined band of a few pixels whose position is ambiguous after the 256x256 resize, so the mean IoU is pulled down by that class while pixel accuracy stays high. "
        "Learning rates in the tried range behave similarly thanks to the pretrained encoder: 1e-4 and 3e-4 are practically tied on VAL (0.8062 and 0.8066) and 1e-3 is about one point lower. Typical failures are thin limbs, tails and fur against similar-coloured backgrounds."
    )

    r.h2("6.4 Instance segmentation (Table 2.3)")
    tried = t23[t23["epochs_run"].notna()]
    r.table(pd.DataFrame({"learning rate": tried["lr"].map(sci), "epoch budget": tried["epochs_budget"].map(whole), "best epoch": tried["best_epoch"].map(whole), "VAL mask AP": tried["val_mask_ap"], "training s": tried["train_seconds"].map(whole)}), "2.3a: Mask R-CNN settings tried on VAL.", float_fmt="{:.4f}", font_pt=8)
    metrics = {"box AP at IoU 0.5": "box_ap50", "box AP 0.5:0.95": "box_ap", "mask AP at IoU 0.5": "mask_ap50", "mask AP 0.5:0.95": "mask_ap", "inference ms/image": "inference_ms_per_image"}
    r.table(pd.DataFrame([{"metric": k, "VAL": ins["val"][v], "TEST": ins["test"][v]} for k, v in metrics.items()]), f"2.3b: the chosen Mask R-CNN (lr {ins['chosen']['lr']:g}, {ins['stats']['parameters'] / 1e6:.1f} M parameters, {ins['stats']['size_MB']:.0f} MB) on VAL and TEST.", float_fmt="{:.3f}", font_pt=8)
    r.figure(f"fig_2_inst_curves_lr{ins['chosen']['lr']:g}", "Training loss and VAL AP per epoch of the chosen Mask R-CNN.", width_cm=14, note="Box and mask AP rise together and most of the gain comes in the first three epochs. Mask AP peaks at epoch 5 and box AP is still rising slightly at epoch 6, so the six-epoch budget is just sufficient.")
    r.table(pd.DataFrame([cmp_]), "2.3c: pet-class IoU of the predicted masks, Mask R-CNN versus U-Net, on the same TEST images.", float_fmt="{:.3f}", note="The two models are practically tied: Mask R-CNN has the slightly higher mean and the U-Net the slightly higher median. The means are pulled down by a few failures (IoU below 0.5 on 4 images for Mask R-CNN and 5 for the U-Net).")
    r.figure("fig_2_inst_vs_sem_examples", "Pet masks on TEST images: ground truth, Mask R-CNN, U-Net.", width_cm=15, note="The U-Net follows the beagle outline more closely (0.95 against 0.91), and Mask R-CNN is slightly better on the lying pinscher (0.80 against 0.77). Both are weakest on the British Shorthair inside a cat house, where Mask R-CNN includes part of the house (0.56) and the U-Net less of it (0.70).")
    r.p(
        f"Interpretation. With a single large object per image, detection is easy (box AP50 {ins['test']['box_ap50']:.3f}); the stricter 0.5:0.95 averages are lower because they demand tight boxes and masks. "
        f"On the same {cmp_['n_images']} TEST images the mean pet IoU is {cmp_['mean_iou_maskrcnn']:.3f} for Mask R-CNN and {cmp_['mean_iou_unet']:.3f} for the U-Net "
        f"(medians {cmp_['median_iou_maskrcnn']:.3f} and {cmp_['median_iou_unet']:.3f}; Mask R-CNN is better on {100 * cmp_['maskrcnn_better_fraction']:.0f}% of the images), i.e. the two models are "
        f"{'practically tied' if abs(cmp_['mean_iou_unet'] - cmp_['mean_iou_maskrcnn']) < 0.01 else ('clearly different' )}. "
        "They fail differently: Mask R-CNN predicts each mask on a 28x28 grid inside the box and upsamples it, which smooths fur outlines and thin tails, but the box limits how far it can leak into the background; "
        "the U-Net predicts at full 256x256 resolution with skip connections, so its outlines are sharper, but without an object prior it can leave holes in the pet or label nearby objects as pet. "
        "Mask R-CNN's structural advantage is that it also returns a box and a score and would separate several pets in one image, which the semantic model cannot do."
    )

    r.h2("6.5 Accuracy versus cost, both milestones")
    r.figure("fig_2_accuracy_vs_cost_all", "TEST accuracy versus inference cost (ms per image) for every configuration of both milestones.")
    r.p(
        "Interpretation. Milestone 1 configurations occupy the cheap, low-accuracy corner (except the backbone + K-NN, which is already competitive at a few milliseconds per image), "
        f"while the fine-tuned networks add {100 * (nets['test_acc'].min() - knn_row['test_acc']):.1f} to {100 * (tuned['test_acc'] - knn_row['test_acc']):.1f} accuracy points over the backbone K-NN for a similar GPU inference cost, but need GPU training. mRMR shows that most of ALL's cost bought nothing. "
        "If training time is the constraint, the frozen backbone with K-NN is the best trade-off; if accuracy is, the tuned classifier is."
    )

    # ------------------------------------------------------------------ discussion
    r.h1("7. Discussion")
    r.bullets(
        [
            "What worked: a single shared recipe (AdamW, warm-up + cosine, label smoothing, light augmentation, early stopping) fine-tuned all three networks without per-model fiddling; mixed precision made the 4 GB GPU sufficient; pretrained encoders made both segmentation models converge in a handful of epochs.",
            "What did not: the random search gave no measurable gain on a strong pretrained model, and learning rates above 5e-4 clearly hurt; the trimap border class is intrinsically ambiguous; Mask R-CNN's mask resolution limits its IoU on fur outlines; batch size was limited to 32 on the 4 GB GPU, which also limited the search space.",
            "Accuracy versus cost: one training run of a classifier takes 2 to 5 minutes (0.7 h for all 12 trials, 1.5 h for the random search) and its weights take 90 to 106 MB; K-NN on the frozen backbone needs no training, but still needs the 21.7 M-parameter backbone. Inference cost is similar. The tuned classifier is the most accurate model of the project.",
            "Limitations: one seed per configuration (differences below about one point are within run-to-run noise); the laptop GPU constrained image sizes and batch sizes; VAL (736 images) is small, so selection noise is about +-1.5 points; COCO-style AP on a one-object-per-image dataset is a coarse measure.",
        ]
    )

    r.h1("8. Individual contributions")
    r.contributions("2.6", ai_reference=11)
    r.references(
        [
            "Ain Shams University, CSE480 Machine Vision, project description, Fall 2026.",
            "O. M. Parkhi, A. Vedaldi, A. Zisserman and C. V. Jawahar, \"Cats and dogs,\" CVPR, 2012.",
            "K. He, X. Zhang, S. Ren and J. Sun, \"Deep residual learning for image recognition,\" CVPR, 2016.",
            "Z. Liu et al., \"Swin Transformer: hierarchical vision transformer using shifted windows,\" ICCV, 2021.",
            "Z. Liu et al., \"A ConvNet for the 2020s,\" CVPR, 2022.",
            "I. Loshchilov and F. Hutter, \"Decoupled weight decay regularization,\" ICLR, 2019.",
            "J. Bergstra and Y. Bengio, \"Random search for hyper-parameter optimization,\" JMLR, 13, 2012.",
            "O. Ronneberger, P. Fischer and T. Brox, \"U-Net: convolutional networks for biomedical image segmentation,\" MICCAI, 2015.",
            "K. He, G. Gkioxari, P. Dollar and R. Girshick, \"Mask R-CNN,\" ICCV, 2017.",
            "T.-Y. Lin et al., \"Microsoft COCO: common objects in context,\" ECCV, 2014.",
            "AI assistance: Claude (Anthropic) was used for code and report preparation.",
        ]
    )

    docx, pdf = r.save("milestone2_report")
    print("written", docx, pdf)


if __name__ == "__main__":
    main()
