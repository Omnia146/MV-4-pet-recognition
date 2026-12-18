"""Build the Milestone 1 report (report/milestone1_report.docx + .pdf) from results/ and features/."""

from __future__ import annotations

import json

import pandas as pd

from cse480.config import ROOT, SEED
from cse480.features_io import FEATURE_DICTIONARY_SCHEMA, load_feature_dictionary, load_meta
from cse480.pipeline import load_json
from cse480.report import Report, fmt_pct

T = ROOT / "results" / "tables"


def team():
    with open(ROOT / "report" / "team.json", encoding="utf-8") as fh:
        return json.load(fh)["members"]


def main() -> None:
    members = team()
    splits = load_json("splits_info")
    t11 = pd.read_csv(T / "table_1_1_preprocessing.csv")
    pre = load_json("preprocessing_choice")
    t12 = pd.read_csv(T / "table_1_2_feature_sets.csv")
    t12b = pd.read_csv(T / "table_1_2b_bovw_vocab.csv")
    t13 = pd.read_csv(T / "table_1_3_knn_grid.csv")
    t14 = pd.read_csv(T / "table_1_4_mrmr.csv")
    t15 = pd.read_csv(T / "table_1_5_cost.csv")
    knn_choice = load_json("knn_choice")
    mrmr = load_json("mrmr_selection")
    hw = load_json("hardware")
    ext = load_json("extraction_summary")
    fd = load_feature_dictionary()
    arch = load_json("architectures") if (T / "architectures.json").exists() else {}

    best12 = t12.iloc[int(t12["val_acc_knn"].idxmax())]
    best_1nn = t12.iloc[int(t12["val_acc_1nn"].idxmax())]
    base11 = t11.iloc[0]
    best11 = t11.iloc[int(t11["val_acc_1nn_handcrafted"].idxmax())]
    mr_best = t14[t14["k"] == mrmr["chosen_k"]].iloc[0]
    all_row = t12[t12["feature_set"] == "all"].iloc[0]
    hc_row = t12[t12["feature_set"] == "handcrafted"].iloc[0]
    bb_row = t12[t12["feature_set"] == "backbone"].iloc[0]
    bovw_row = t12[t12["feature_set"] == "bovw"].iloc[0]

    r = Report("Milestone 1: Features and Nearest-Neighbour Classification", "Oxford-IIIT Pet, 37 breeds", [m["name"] for m in members])

    # ------------------------------------------------------------------ summary
    r.h1("1. Summary")
    r.p(
        f"We built three feature extractors for the Oxford-IIIT Pet dataset and evaluated them with nearest-neighbour "
        f"classifiers written from scratch. The official trainval set was split into TRAIN ({splits['sizes']['train']}) and "
        f"VAL ({splits['sizes']['val']}) images, stratified by breed with seed {SEED}; the official test set is TEST ({splits['sizes']['test']}). "
        f"Everything was fitted on TRAIN, every setting was chosen on VAL and TEST was evaluated once per final setting."
    )
    r.bullets(
        [
            f"Preprocessing (Table 1.1): the baseline (128x128, no filtering) gave {fmt_pct(base11['val_acc_1nn_handcrafted'])} 1-NN VAL accuracy on all handcrafted features; "
            f"the best single change was '{best11['variant']}' with {fmt_pct(best11['val_acc_1nn_handcrafted'])}, so the final pipeline is: {best11['pipeline']}.",
            f"Feature sets (Table 1.2): the frozen DeiT-S backbone is by far the strongest representation ({fmt_pct(bb_row['test_acc_knn'])} TEST accuracy with K-NN), "
            f"the best handcrafted set reaches {fmt_pct(hc_row['test_acc_knn'])} and BoVW {fmt_pct(bovw_row['test_acc_knn'])}; concatenating everything (ALL) gives {fmt_pct(all_row['test_acc_knn'])}.",
            f"Best overall K-NN on VAL: {best12['feature_set']} features with K={int(best12['knn_K'])}, {best12['knn_metric']} distance: "
            f"{fmt_pct(best12['val_acc_knn'])} VAL, {fmt_pct(best12['test_acc_knn'])} TEST accuracy, macro-F1 {best12['test_f1_knn']:.3f}.",
            f"mRMR (Table 1.4): k={mrmr['chosen_k']} of the {fd['n_features']} ALL features was chosen on VAL ({fmt_pct(mr_best['val_acc_knn'])} VAL, {fmt_pct(mr_best['test_acc_knn'])} TEST); "
            f"the selector overwhelmingly picks backbone dimensions ({int(mr_best['n_backbone'])} of {mrmr['chosen_k']}).",
            f"Main finding: with a nearest-neighbour classifier the representation matters far more than the classifier setting; "
            f"a frozen ImageNet transformer embedding of 384 numbers beats {int(hc_row['n_features'])} handcrafted numbers by a wide margin at a fraction of the prediction cost, "
            f"and cosine distance suits the embedding and histogram-type features while Euclidean is adequate for standardised statistics.",
        ]
    )
    r.page_break()

    # ------------------------------------------------------------------ data
    r.h1("2. Data and splits")
    r.p(
        "Oxford-IIIT Pet contains 7,349 colour images of 37 cat and dog breeds (about 200 per breed) at varying sizes, each with a breed label "
        "and a trimap (pet, background, border). We downloaded it with torchvision.datasets.OxfordIIITPet. The official trainval list "
        f"(3,680 images) was split once into TRAIN and VAL by our own seeded stratified split (per breed, a random 20% of its images goes to VAL, seed {SEED}); the official test "
        "list is TEST. The three index files splits/train.txt, splits/val.txt and splits/test.txt hold one '<image_id> <label>' line per image "
        "and every script loads images only through them, so all experiments of both milestones use identical sets."
    )
    sizes = pd.DataFrame([{"split": k, "images": v, "min per breed": min(splits["per_class_counts"][k]), "max per breed": max(splits["per_class_counts"][k])} for k, v in splits["sizes"].items()])
    r.table(sizes, "1.0: split sizes (stratified by breed).")

    # ------------------------------------------------------------------ methods
    r.h1("3. Methods")
    r.h2("3.1 Preprocessing (from scratch)")
    r.p(
        "All steps are our own code; the library is used only for I/O, resizing, the convolution kernel application (cv2.filter2D), colour conversion and histogram counting. "
        "The pipeline order is resize -> filter -> contrast -> normalisation. Filters: mean 3x3 and Gaussian 5x5 (sigma 1) via our own kernels, median 3x3 via a sliding window. "
        "Contrast: histogram equalisation of the V channel of HSV using our own cumulative histogram, and a 2-98 percentile linear contrast stretch per channel. "
        "Normalisation: per-image z-score of all intensities mapped back to uint8 (0 -> 128, +-3 sigma -> 0/255). Resolutions 128, 96 and 64. "
        "One step was changed at a time from the baseline (128x128, nothing else) with the descriptor and the classifier fixed (all handcrafted families, 1-NN Euclidean)."
    )
    r.h2("3.2 Method 1: handcrafted descriptors")
    p = ext["handcrafted"]["params"]
    r.bullets(
        [
            f"Family A, colour ({len([e for e in fd['features'] if e['family'] == 'colour'])} values): mean, standard deviation, skewness and excess kurtosis of each RGB and HSV channel (24), "
            f"a {p['colour']['rgb_bins']}-bin histogram per RGB channel (48) and an {p['colour']['hue_bins']}-bin hue histogram; histograms are normalised to sum to one.",
            f"Family B, texture: uniform LBP with P={p['lbp']['P']} neighbours on a circle of radius R={p['lbp']['R']} sampled bilinearly, 59 bins "
            f"(58 uniform patterns + 1 bin for all non-uniform), on the whole image and on a {p['lbp']['grid'][0]}x{p['lbp']['grid'][1]} grid (590 values); "
            f"GLCM on grey quantised to {p['glcm']['levels']} levels for distances {p['glcm']['distances']} and angles {p['glcm']['angles']} degrees, symmetric and normalised, "
            "with contrast, homogeneity, energy, correlation and entropy (40 values).",
            f"Family C, gradients: HOG with centred-difference gradients, {p['hog']['bins']} unsigned orientation bins with linear interpolation between bins, "
            f"{p['hog']['cells_per_side']}x{p['hog']['cells_per_side']} cells (cell size = image size / 8 so the length is resolution-independent), "
            f"{p['hog']['block']}x{p['hog']['block']}-cell blocks with stride one cell and L2-Hys normalisation (1764 values); "
            f"and a pooled HOG that average-pools the cell histograms to {p['phog']['pool']}x{p['phog']['pool']} and L2-normalises (144 values).",
        ]
    )
    r.h2("3.3 Method 2: frozen pretrained transformer")
    bb = ext["backbone"]
    r.p(
        f"{bb['network']}, timm name {bb['timm_name']}, weights {bb['weights']}. Images are resized to 224x224 and normalised with the ImageNet mean and standard deviation; "
        f"the classification head is removed so the forward pass returns the {bb['output']}. The network has {bb['parameters'] / 1e6:.1f} M parameters, all frozen; "
        "vectors were computed once with mixed precision on the GPU and cached to features/backbone_<split>_X.npy."
    )
    r.h2("3.4 Method 3: Bag of Visual Words")
    bv = ext["bovw"]
    r.p(
        f"SIFT keypoints and descriptors (OpenCV) on the 224x224 grey image. A random subsample of at most {bv['max_descriptors_per_image_for_kmeans']} descriptors per TRAIN image "
        f"was clustered with {bv['kmeans']}. Every descriptor of an image is assigned to its nearest word with our own vectorised Euclidean assignment and the word histogram is L1-normalised. "
        f"The vocabulary size was chosen on VAL from {bv['vocab_sizes_tried']} using 1-NN accuracy (Table 1.2b): {bv['vocabulary_size']} words."
    )
    r.h2("3.5 Feature matrix and feature dictionary")
    r.p(
        "Each method and the concatenation ALL are stored as features/<method>_<split>_X.npy (float32, images x features) with features/<method>_<split>_y.npy labels, "
        f"plus a <method>_meta.json with settings and time per image. features/feature_dictionary.json describes every one of the {fd['n_features']} columns of ALL with the schema below."
    )
    r.table(pd.DataFrame([{"field": k, "meaning": v} for k, v in FEATURE_DICTIONARY_SCHEMA.items()]), "1.0b: feature dictionary JSON schema (top level: schema, n_features, features[]).")
    ex = fd["features"][0]
    r.p("Example entry: " + json.dumps(ex))
    r.h2("3.6 mRMR feature selection")
    mi = mrmr["info"]
    r.p(
        f"We used {mi['package']} {mi['version']} ({mi['function']}). Relevance: {mi['relevance']}. Redundancy: {mi['redundancy']}. "
        f"The greedy criterion combines them as a {mi['combination']}. The selector is fitted on the original (unstandardised) TRAIN values of ALL; "
        "k was chosen on VAL from {20, 50, 100}; the selected columns keep their original values and the classifier standardises them with TRAIN statistics as always."
    )
    r.h2("3.7 Nearest-neighbour classifiers")
    r.p(
        "1-NN and K-NN are implemented with NumPy only. Every feature is standardised with TRAIN mean and standard deviation (constant columns are left at zero). "
        "Distances between a chunk of query images and all TRAIN images are computed with one matrix product (||q||^2 + ||x||^2 - 2 q.x for Euclidean, 1 - cosine for cosine); "
        "the loop is over chunks of 512 query images, never over pairs. K-NN takes a majority vote over the K nearest; ties are broken by the label of the nearest tied neighbour. "
        "The grid is K in {3, 5, 9, 15} x {Euclidean, cosine} with uniform weights, searched on VAL separately for every feature set (ties -> smaller K, then Euclidean)."
    )

    # ------------------------------------------------------------------ architectures
    r.h1("4. Network architectures")
    r.p(
        "Milestone 1 uses a single network, the frozen DeiT-S/16 backbone. Input 3x224x224; a 16x16 patch embedding gives 196 tokens of 384 dimensions, a class token and "
        "learned position embeddings are added, 12 transformer encoder blocks (6 heads, MLP ratio 4) follow, and the class token after the final LayerNorm is the 384-d output. "
        f"All {bb['parameters'] / 1e6:.1f} M parameters are pretrained on ImageNet-1k and frozen; no head is attached (the nearest-neighbour classifier plays that role)."
    )
    r.figure("fig_arch_backbone_deit_s", "Block diagram of the frozen DeiT-S backbone with output sizes and parameter counts per block.")

    # ------------------------------------------------------------------ protocol
    r.h1("5. Protocol")
    r.bullets(
        [
            "Fitted on TRAIN only: feature standardisation, the BoVW k-means vocabulary, the mRMR selector and the nearest-neighbour reference set.",
            "Chosen on VAL: the preprocessing configuration, the BoVW vocabulary size, K and the distance for every feature set, and the number of mRMR features.",
            "Evaluated on TEST once per chosen setting (the TEST column of Tables 1.3 and 1.4 for non-chosen settings is reported for completeness only and was never used for a decision).",
            f"Seeds: {SEED} for Python, NumPy, scikit-learn (split and k-means) and PyTorch.",
            f"Hardware: {hw.get('cpu')}, {hw.get('logical_cores')} logical cores, {hw.get('ram_gb', 16)} GB RAM, {hw.get('gpu', 'no GPU')} ({hw.get('gpu_vram_gb', '')} GB), {hw.get('os')}, Python {hw.get('python')}, torch {hw.get('torch')}.",
            "Time budget: handcrafted extraction runs in parallel on 8 cores; per-image times in the tables are single-core CPU seconds per image (the GPU backbone time is wall-clock per image at batch 64).",
        ]
    )

    # ------------------------------------------------------------------ results
    r.h1("6. Results")
    r.h2("Table 1.1: preprocessing")
    cols = ["variant", "val_acc_1nn_handcrafted", "val_acc_1nn_colour", "val_acc_1nn_lbp", "val_acc_1nn_glcm", "val_acc_1nn_hog", "n_features", "total_ms_per_image"]
    r.table(t11[cols].rename(columns={"val_acc_1nn_handcrafted": "VAL acc (all handcrafted)", "val_acc_1nn_colour": "colour", "val_acc_1nn_lbp": "LBP", "val_acc_1nn_glcm": "GLCM", "val_acc_1nn_hog": "HOG", "total_ms_per_image": "ms/image"}), "1.1: 1-NN VAL accuracy for one preprocessing change at a time (descriptor and classifier fixed).", float_fmt="{:.3f}")
    r.figure("fig_1_preprocessing_val_acc", "1-NN VAL accuracy of all handcrafted features for each preprocessing variant.")
    worst11 = t11.iloc[int(t11["val_acc_1nn_handcrafted"].idxmin())]
    r.p(
        f"Interpretation. Starting from {fmt_pct(base11['val_acc_1nn_handcrafted'])}, the variant '{best11['variant']}' is the best ({fmt_pct(best11['val_acc_1nn_handcrafted'])}) and "
        f"'{worst11['variant']}' the worst ({fmt_pct(worst11['val_acc_1nn_handcrafted'])}). The per-family columns show which features each step touches: smoothing filters mostly change the "
        "texture families (LBP thresholds on tiny differences, so noise removal changes its histograms), the contrast steps change colour moments and GLCM, and the normalisation step rescales "
        "intensities so that colour statistics become brightness-invariant. Resolution changes the amount of texture detail seen by LBP/GLCM while the HOG length stays fixed by design. "
        f"We chose the final configuration on VAL accuracy alone, not on appearance: {best11['pipeline']}."
    )
    for step in ("mean3x3", "gaussian5x5", "median3x3", "equalise", "stretch", "normalise", "resize96", "resize64"):
        r.figure(f"fig_1_pre_{step}", f"Example images and grey histograms before and after '{step}'.", width_cm=14)

    r.h2("Table 1.2: feature sets")
    cols = ["feature_set", "n_features", "val_acc_1nn", "test_acc_1nn", "test_f1_1nn", "knn_K", "knn_metric", "val_acc_knn", "test_acc_knn", "test_f1_knn"]
    r.table(t12[cols], "1.2: feature count, 1-NN and tuned K-NN accuracy and macro-F1 on VAL and TEST per feature set.")
    r.table(t12b, "1.2b: BoVW vocabulary size chosen on VAL (1-NN).")
    r.p(
        f"Interpretation. The ranking is stable across VAL and TEST and across 1-NN and K-NN: backbone ({fmt_pct(bb_row['test_acc_knn'])}) >> ALL ({fmt_pct(all_row['test_acc_knn'])}) > "
        f"handcrafted ({fmt_pct(hc_row['test_acc_knn'])}) > BoVW ({fmt_pct(bovw_row['test_acc_knn'])}). Among the handcrafted families, "
        + ", ".join(f"{row['feature_set']} {fmt_pct(row['test_acc_knn'])}" for _, row in t12[t12["feature_set"].isin(['colour', 'lbp', 'glcm', 'hog', 'phog'])].iterrows())
        + ". Breed identity is a fine-grained problem: colour and texture statistics separate some breeds (e.g. Sphynx, Bengal) but are confounded by background and pose, which the "
        "ImageNet-trained transformer has learned to ignore. Concatenating all features does not reach the backbone alone because after standardisation the "
        f"{int(hc_row['n_features'])} noisy handcrafted dimensions dominate the Euclidean / cosine distance; this motivates feature selection (Table 1.4). "
        "Macro-F1 tracks accuracy closely because the classes are balanced."
    )
    for fs in ("backbone", "all", "handcrafted"):
        r.figure(f"fig_1_confusion_knn_{fs}", f"Confusion matrix on TEST, tuned K-NN, {fs} features (row-normalised).", width_cm=13)
    r.figure("fig_1_colour_lbp_histograms", "Colour (RGB and hue) and uniform-LBP histograms for images of different breeds.")
    r.table(pd.read_csv(T / "fig_1_glcm_statistics_examples.csv").iloc[:, :8], "1.2c: GLCM statistics (distance 1, angle 0) for the same example images.", float_fmt="{:.3f}")
    r.figure("fig_1_hog_lbp_keypoints", "Example images with LBP code image, HOG cell histograms and the 100 strongest SIFT keypoints.")

    r.h2("Table 1.3: K-NN grid")
    piv = t13.pivot_table(index="feature_set", columns=["metric", "K"], values="val_acc").reset_index()
    piv.columns = ["feature_set"] + [f"{m[:3]} K={k}" for m, k in piv.columns[1:]]
    chosen = t13[t13["chosen"]][["feature_set", "K", "metric", "val_acc", "test_acc"]].rename(columns={"K": "chosen K", "metric": "chosen metric", "val_acc": "VAL acc", "test_acc": "TEST acc (once)"})
    r.table(piv.merge(chosen, on="feature_set"), "1.3: VAL accuracy per (K, distance) and the chosen setting with its single TEST evaluation.", float_fmt="{:.3f}", font_pt=7)
    r.figure("fig_1_val_acc_vs_K_euclidean", "VAL accuracy versus K for every feature set, Euclidean distance.")
    r.figure("fig_1_val_acc_vs_K_cosine", "VAL accuracy versus K for every feature set, cosine distance.")
    cos_sets = [fs for fs, c in knn_choice.items() if c["metric"] == "cosine"]
    euc_sets = [fs for fs, c in knn_choice.items() if c["metric"] == "euclidean"]
    r.p(
        f"Interpretation. Cosine distance was chosen for {', '.join(cos_sets) or 'no feature set'} and Euclidean for {', '.join(euc_sets) or 'no feature set'}. "
        "Cosine compares directions and ignores the overall vector length, which suits features that are histograms or embeddings whose magnitude carries little class "
        "information (BoVW word frequencies, LBP / HOG histograms, the transformer embedding); Euclidean is competitive for low-dimensional standardised statistics (colour moments, GLCM) "
        "where the magnitude of each z-scored value is itself informative. Larger K smooths label noise but with only about 80 TRAIN images per breed, K beyond 9 starts to pull in "
        "neighbours of other breeds; the accuracy-vs-K curves are flat for strong features and peak early for weak ones."
    )

    r.h2("Table 1.4: feature selection")
    cols = ["k", "selection_seconds", "val_acc_1nn", "test_acc_1nn", "knn_setting", "val_acc_knn", "test_acc_knn", "test_f1_knn", "n_handcrafted", "n_backbone", "n_bovw", "n_colour", "n_lbp", "n_glcm", "n_hog", "n_phog"]
    r.table(t14[cols], f"1.4: mRMR on ALL for k in {{20, 50, 100}}; classifier = K-NN setting chosen for ALL (K={knn_choice['all']['K']}, {knn_choice['all']['metric']}); chosen k = {mrmr['chosen_k']}.", float_fmt="{:.3f}", font_pt=7)
    r.figure("fig_1_val_acc_vs_k_mrmr", "VAL accuracy versus the number of mRMR-selected features.")
    top = pd.DataFrame(mrmr["selected"][str(mrmr["chosen_k"])][:15])[["rank", "name", "family", "relevance_F"]]
    r.table(top, f"1.4b: first 15 features selected by mRMR (k={mrmr['chosen_k']}) with their F-statistic relevance.", float_fmt="{:.1f}")
    r.p(
        f"Interpretation. mRMR reduces ALL from {fd['n_features']} to {mrmr['chosen_k']} columns and the K-NN accuracy goes from {fmt_pct(all_row['test_acc_knn'])} (ALL) to "
        f"{fmt_pct(mr_best['test_acc_knn'])} on TEST, i.e. selection removes the noisy handcrafted dimensions that dragged ALL below the backbone alone. "
        f"The selected set is dominated by backbone dimensions ({int(mr_best['n_backbone'])}/{mrmr['chosen_k']}); "
        + (
            "the handcrafted features that survive are " + ", ".join(f"{f} ({int(mr_best['n_' + f])})" for f in ("colour", "lbp", "glcm", "hog", "phog") if mr_best["n_" + f] > 0) + ". "
            if any(mr_best["n_" + f] > 0 for f in ("colour", "lbp", "glcm", "hog", "phog"))
            else "no handcrafted or BoVW column has a high enough F-statistic to enter the ranking before the backbone dimensions, so none is selected at any k. "
        )
        + "The F-statistic relevance favours features whose class means differ strongly relative to their within-class spread; the backbone dimensions win by orders of magnitude "
        "and are nearly uncorrelated with each other, so the redundancy penalty barely reorders them. Selection time grows roughly linearly with k because each greedy step "
        f"recomputes correlations with the newly added feature (implementation used: {mrmr.get('implementation_used', 'library')})."
    )

    r.h2("Table 1.5: cost")
    r.table(t15, "1.5: extraction time and memory per method, mRMR selection time per k, K-NN prediction time per image per K, and hardware.", float_fmt="{:.3f}", font_pt=7)
    r.figure("fig_1_accuracy_vs_cost", "TEST accuracy versus cost (extraction + prediction ms per image) for every Milestone 1 configuration.")
    bb_cost = t15[t15["item"] == "features: backbone"].iloc[0]
    hc_cost = t15[t15["item"] == "features: handcrafted"].iloc[0]
    r.p(
        f"Interpretation. The backbone costs {bb_cost['extraction_ms_per_image']:.1f} ms per image on the GPU and {int(bb_cost['n_features'])} floats of storage, against "
        f"{hc_cost['extraction_ms_per_image']:.1f} ms of single-core CPU time and {int(hc_cost['n_features'])} floats for the handcrafted set, so it is both the most accurate and one of the cheapest "
        "representations at prediction time (K-NN time is linear in the feature count). BoVW is the most expensive handcrafted-style method because SIFT detection dominates. "
        "mRMR adds a one-off selection cost but makes every later prediction cheaper. Prediction time barely depends on K because the distance matrix dominates."
    )

    # ------------------------------------------------------------------ discussion
    r.h1("7. Discussion")
    r.bullets(
        [
            f"What worked: the frozen DeiT-S embedding with cosine K-NN ({fmt_pct(bb_row['test_acc_knn'])} TEST) and mRMR on ALL ({fmt_pct(mr_best['test_acc_knn'])}); the from-scratch descriptors behave as expected on the unit tests and their figures, and the one-change-at-a-time preprocessing study isolates each step's effect.",
            f"What did not: handcrafted features alone stay far below the backbone ({fmt_pct(hc_row['test_acc_knn'])}) because breed is a fine-grained, pose- and background-sensitive label; BoVW ({fmt_pct(bovw_row['test_acc_knn'])}) suffers from the small vocabulary and the loss of spatial layout; naive concatenation (ALL) is hurt by dimensionality.",
            "Accuracy versus cost: the backbone wins on both axes at inference time; its only cost is the one-off GPU pass and the dependence on pretrained weights. Handcrafted features are cheap to store but expensive to compute in pure NumPy (LBP interpolation and HOG dominate).",
            "Limitations: nearest-neighbour classifiers cannot reweight dimensions, so they are especially sensitive to irrelevant features; our preprocessing search is greedy (one change from the baseline, no combinations); per-image times are measured on one laptop and depend on the implementation language; K-NN ties and the choice of tie-break rule can move results by a few images.",
        ]
    )

    # ------------------------------------------------------------------ contributions
    r.h1("8. Individual contributions")
    r.table(pd.DataFrame(members)[["name", "id", "contributions"]], "1.7: who did what.")
    r.p("Every member can explain and modify any part of the code; the demonstration notebook notebooks/demo_reproduce_table_1_2.ipynb reproduces Table 1.2 from the cached features in a few minutes.")

    docx, pdf = r.save("milestone1_report")
    print("written", docx, pdf)


if __name__ == "__main__":
    main()
