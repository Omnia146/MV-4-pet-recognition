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
        return json.load(fh)


def main() -> None:
    info = team()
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

    r = Report("Oxford-IIIT Pet Recognition", "Features and Nearest-Neighbour Classification", "Milestone 1 Report", info, abstract=(
        "This report presents breed recognition on the Oxford-IIIT Pet dataset (37 breeds) with fixed features and nearest-neighbour classifiers. Preprocessing, handcrafted colour, texture and "
        "gradient descriptors, a Bag of Visual Words and the 1-NN and K-NN classifiers were written from scratch in NumPy and compared with the embedding of a frozen DeiT-S transformer. "
        f"All settings were chosen on a validation set and tested on {splits['sizes']['test']:,} images. The frozen backbone reaches {fmt_pct(bb_row['test_acc_knn'])} test accuracy, against {fmt_pct(hc_row['test_acc_knn'])} for all "
        f"handcrafted features and {fmt_pct(bovw_row['test_acc_knn'])} for the Bag of Visual Words. mRMR selection of {mrmr['chosen_k']} out of {fd['n_features']} features recovers {fmt_pct(mr_best['test_acc_knn'])}, because it keeps only backbone features."
    ))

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
            f"and cosine distance was at least as good as Euclidean for every feature set at its best K.",
        ]
    )
    r.repository("Code, cached features, results and the demonstration notebook are available at")
    r.page_break()

    # ------------------------------------------------------------------ data
    r.h1("2. Data and splits")
    r.p(
        "Oxford-IIIT Pet [2] contains 7,349 colour images of 37 cat and dog breeds (about 200 per breed) at varying sizes, each with a breed label "
        "and a trimap (pet, background, border). We downloaded it with torchvision.datasets.OxfordIIITPet. The official trainval list "
        f"(3,680 images) was split once into TRAIN and VAL by our own seeded stratified split (per breed, a random 20% of its images goes to VAL, seed {SEED}); the official test "
        "list is TEST. The three index files splits/train.txt, splits/val.txt and splits/test.txt hold one '<image_id> <label>' line per image "
        "and every script loads images only through them, so all experiments of both milestones use identical sets."
    )
    sizes = pd.DataFrame([{"split": k, "images": v, "min per breed": min(splits["per_class_counts"][k]), "max per breed": max(splits["per_class_counts"][k])} for k, v in splits["sizes"].items()])
    r.table(sizes, "1.0: split sizes (stratified by breed).", note="Every breed keeps roughly the same share in TRAIN and VAL, so accuracy and macro-F1 are comparable. VAL is small: one image is 0.14 accuracy points, so differences of about a point between settings are weak evidence.")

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
            f"Family B, texture: uniform LBP [3] with P={p['lbp']['P']} neighbours on a circle of radius R={p['lbp']['R']} sampled bilinearly, 59 bins "
            f"(58 uniform patterns + 1 bin for all non-uniform), on the whole image and on a {p['lbp']['grid'][0]}x{p['lbp']['grid'][1]} grid (590 values); "
            f"GLCM [4] on grey quantised to {p['glcm']['levels']} levels for distances {p['glcm']['distances']} and angles {p['glcm']['angles']} degrees, symmetric and normalised, "
            "with contrast, homogeneity, energy, correlation and entropy (40 values).",
            f"Family C, gradients: HOG [5] with centred-difference gradients, {p['hog']['bins']} unsigned orientation bins with linear interpolation between bins, "
            f"{p['hog']['cells_per_side']}x{p['hog']['cells_per_side']} cells (cell size = image size / 8 so the length is resolution-independent), "
            f"{p['hog']['block']}x{p['hog']['block']}-cell blocks with stride one cell and L2-Hys normalisation (1764 values); "
            f"and a pooled HOG that average-pools the cell histograms to {p['phog']['pool']}x{p['phog']['pool']} and L2-normalises (144 values).",
        ]
    )
    r.h2("3.3 Method 2: frozen pretrained transformer")
    bb = ext["backbone"]
    r.p(
        f"{bb['network']}, timm name {bb['timm_name']}, weights {bb['weights']} [6]. Images are resized to 224x224 and normalised with the ImageNet mean and standard deviation; "
        f"the classification head is removed so the forward pass returns the {bb['output']}. The network has {bb['parameters'] / 1e6:.1f} M parameters, all frozen; "
        "vectors were computed once with mixed precision on the GPU and cached to features/backbone_<split>_X.npy."
    )
    r.h2("3.4 Method 3: Bag of Visual Words")
    bv = ext["bovw"]
    r.p(
        f"The method follows [8]: SIFT keypoints and descriptors [7] (OpenCV) on the 224x224 grey image. A random subsample of at most {bv['max_descriptors_per_image_for_kmeans']} descriptors per TRAIN image "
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
    if mrmr.get("implementation_used") == "library":
        source = f"We used {mi['package']} {mi['version']} ({mi['function']}). "
    else:
        source = (
            "The reference method is mrmr_classif from the mrmr_selection package [10], version 0.2.8, which implements minimum redundancy, maximum relevance selection [9], with its default settings. Windows Application Control blocked the package's compiled "
            "dependencies on the experiment laptop, so the results come from our own NumPy implementation of the same algorithm (cse480.selection.mrmr_fcq). "
        )
        if (T / "mrmr_library_check.json").exists():
            check = load_json("mrmr_library_check")
            source += f"We later ran the library itself (version {check['version']}) on a second computer with the same TRAIN matrix: " + (
                "it selected exactly the same features in the same order for k = 20, 50 and 100. "
                if check["identical"]
                else "it shares " + ", ".join(f"{v['common_features']} of {k}" for k, v in check["per_k"].items()) + " features with our selection. "
            )
    r.p(
        source + f"Relevance: {mi['relevance']}. Redundancy: {mi['redundancy']}. "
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
            f"Seeds: {SEED} for Python, NumPy (including the split and k-means) and PyTorch.",
            f"Hardware: {hw.get('cpu')}, {hw.get('logical_cores')} logical cores, {hw.get('ram_gb', 16)} GB RAM, {hw.get('gpu', 'no GPU')} ({hw.get('gpu_vram_gb', '')} GB), {hw.get('os')}, Python {hw.get('python')}, torch {hw.get('torch')}.",
            "Time budget: handcrafted extraction runs in parallel on 8 cores; per-image times in the tables are single-core CPU seconds per image (the GPU backbone time is wall-clock per image at batch 64).",
        ]
    )

    # ------------------------------------------------------------------ results
    r.h1("6. Results")
    r.h2("6.1 Preprocessing (Table 1.1)")
    cols = ["variant", "val_acc_1nn_handcrafted", "val_acc_1nn_colour", "val_acc_1nn_lbp", "val_acc_1nn_glcm", "val_acc_1nn_hog", "n_features", "total_ms_per_image"]
    r.table(t11[cols].rename(columns={"val_acc_1nn_handcrafted": "VAL acc (all handcrafted)", "val_acc_1nn_colour": "colour", "val_acc_1nn_lbp": "LBP", "val_acc_1nn_glcm": "GLCM", "val_acc_1nn_hog": "HOG", "total_ms_per_image": "ms/image"}), "1.1: 1-NN VAL accuracy for one preprocessing change at a time (descriptor and classifier fixed).", float_fmt="{:.3f}")
    r.figure("fig_1_preprocessing_val_acc", "1-NN VAL accuracy of all handcrafted features for each preprocessing variant.", note="All variants lie within about two accuracy points (15 of the 736 VAL images), so preprocessing is a minor factor compared with the choice of features. Normalisation and the median filter are the only steps clearly above the baseline; both smaller resolutions and the two linear smoothing filters are below it.")
    worst11 = t11.iloc[int(t11["val_acc_1nn_handcrafted"].idxmin())]
    r.p(
        f"Interpretation. Starting from {fmt_pct(base11['val_acc_1nn_handcrafted'])}, the variant '{best11['variant']}' is the best ({fmt_pct(best11['val_acc_1nn_handcrafted'])}) and "
        f"'{worst11['variant']}' the worst ({fmt_pct(worst11['val_acc_1nn_handcrafted'])}). The per-family columns show which features each step touches: smoothing filters mostly change the "
        "texture families (LBP thresholds on tiny differences, so noise removal changes its histograms), the contrast steps change colour moments and GLCM, and the normalisation step rescales "
        "intensities so that colour statistics become brightness-invariant. Resolution changes the amount of texture detail seen by LBP/GLCM while the HOG length stays fixed by design. "
        f"We chose the final configuration on VAL accuracy alone, not on appearance: {best11['pipeline']}."
    )
    acc = t11.set_index("variant")["val_acc_1nn_handcrafted"].map(fmt_pct)
    base = acc["baseline"]
    steps = {
        "mean3x3": f"The mean filter blurs fur detail while the histogram keeps its overall shape. Losing that detail costs accuracy: {acc['filter=mean']} against {base} for the baseline.",
        "gaussian5x5": f"The Gaussian filter also softens edges and leaves the histogram almost unchanged. The result equals the mean filter ({acc['filter=gaussian']}), again below the baseline ({base}).",
        "median3x3": f"The median filter removes small speckles but keeps edges sharper than the two linear filters. It is the only filter that helps ({acc['filter=median']} against {base}), at the highest preprocessing cost.",
        "equalise": f"Equalisation flattens the histogram and brightens dark images such as the Abyssinian, but it also amplifies the background. The gain is within noise ({acc['contrast=equalise']} against {base}).",
        "stretch": f"Stretching spreads each channel over the full range, with small peaks at 0 and 255 from the clipped 2% tails, and it shifts the colour balance. All-handcrafted accuracy does not change ({acc['contrast=stretch']}), while the colour family alone gets worse (Table 1.1).",
        "normalise": f"Normalisation centres every histogram near 128, so dark and bright photographs become comparable. It gives the best VAL accuracy ({acc['normalise=on']} against {base}) and was selected for this reason, although the images look flatter.",
        "resize96": f"At 96x96 the histogram shape is preserved and only the pixel count falls. Some fine texture is lost and accuracy drops to {acc['size=96']}, while extraction takes about half the time.",
        "resize64": f"At 64x64 the images are visibly blocky, although the histograms still look the same. This is the lowest accuracy ({acc['size=64']}): the grey-level distribution survives, the fur texture does not.",
    }
    for step, note in steps.items():
        r.figure(f"fig_1_pre_{step}", f"Example images and grey histograms before and after '{step}'.", width_cm=14, note=note)

    r.h2("6.2 Feature sets (Table 1.2)")
    cols = ["feature_set", "n_features", "val_acc_1nn", "test_acc_1nn", "test_f1_1nn", "knn_K", "knn_metric", "val_acc_knn", "test_acc_knn", "test_f1_knn"]
    short12 = ["feature set", "features", "1-NN VAL", "1-NN TEST", "1-NN F1", "K", "distance", "K-NN VAL", "K-NN TEST", "K-NN F1"]
    r.table(t12[cols].set_axis(short12, axis=1), "1.2: feature count, 1-NN and tuned K-NN accuracy and macro-F1 on VAL and TEST per feature set.")
    r.table(t12b.set_axis(["vocabulary", "1-NN VAL", "k-means s", "encoding ms/image"], axis=1), "1.2b: BoVW vocabulary size chosen on VAL (1-NN).", note="A vocabulary of 200 words is best. With 100 words different local patterns share a word; with 500 the histograms of single images become sparse and the distances noisy. All three values are low and close together, so vocabulary size is not what limits BoVW.")
    r.p(
        f"Interpretation. The ranking is stable across VAL and TEST and across 1-NN and K-NN: backbone ({fmt_pct(bb_row['test_acc_knn'])}) >> ALL ({fmt_pct(all_row['test_acc_knn'])}) > "
        f"handcrafted ({fmt_pct(hc_row['test_acc_knn'])}) > BoVW ({fmt_pct(bovw_row['test_acc_knn'])}). Among the handcrafted families, "
        + ", ".join(f"{row['feature_set']} {fmt_pct(row['test_acc_knn'])}" for _, row in t12[t12["feature_set"].isin(['colour', 'lbp', 'glcm', 'hog', 'phog'])].iterrows())
        + ". Breed identity is a fine-grained problem: colour and texture statistics separate a few breeds (Egyptian Mau, Havanese and Bombay reach about 25% recall) but are confounded by background and pose, which the "
        "ImageNet-trained transformer has learned to ignore. Concatenating all features does not reach the backbone alone because after standardisation the "
        f"{int(hc_row['n_features'])} noisy handcrafted dimensions dominate the Euclidean / cosine distance; this motivates feature selection (Table 1.4). "
        "Macro-F1 tracks accuracy closely because the classes are balanced."
    )
    notes = {
        "backbone": "The matrix is almost diagonal. The remaining errors are between look-alike breeds: Ragdoll predicted as Birman (25 images), Staffordshire Bull Terrier and American Pit Bull Terrier in both directions (22 and 17), and British Shorthair as Russian Blue (16).",
        "all": "The diagonal is still visible but weaker. Abyssinian is recognised in only about a quarter of its images, and predictions pile up in a few columns such as English Setter (154 predictions for 100 images), which is typical of nearest neighbours in a high-dimensional noisy space.",
        "handcrafted": "There is hardly any diagonal. Predictions concentrate on a few 'hub' breeds (English Setter 178, Leonberger 158, Pug 144), so the classifier mostly matches background, colour and pose rather than breed.",
    }
    for fs, note in notes.items():
        r.figure(f"fig_1_confusion_knn_{fs}", f"Confusion matrix on TEST, tuned K-NN, {fs} features (row-normalised).", width_cm=13, note=note)
    r.figure("fig_1_colour_lbp_histograms", "Colour (RGB and hue) and uniform-LBP histograms for images of different breeds.", note="The histograms describe the whole photograph, not only the pet. The Abyssinian image has a second hue peak from the blue cloth, and the regular carpet behind the Bengal produces isolated LBP peaks. This explains why colour and texture alone confuse breeds.")
    glcm = pd.read_csv(T / "fig_1_glcm_statistics_examples.csv").iloc[:, [0, 2, 3, 4, 5, 6]]
    r.table(glcm.rename(columns=lambda c: c.rsplit("_", 1)[-1]), "1.2c: GLCM statistics (distance 1, angle 0) for the same example images.", float_fmt="{:.3f}", note="The Bengal image has by far the highest contrast (0.889) and entropy and the lowest correlation, caused by the striped coat and the vertical carpet pattern. The smooth Abyssinian image has the lowest contrast (0.124). The statistics measure texture strength well, but one image per breed cannot show that they identify the breed.")
    r.figure("fig_1_hog_lbp_keypoints", "Example images with LBP code image, HOG cell histograms and the 100 strongest SIFT keypoints.", note="LBP responds to fine texture everywhere, including the background; HOG keeps the coarse outline of ears, face and body; SIFT keypoints gather on eyes, ears and coat markings but also on background clutter. None of the three knows where the pet is, which limits all of them.")

    r.h2("6.3 K-NN grid (Table 1.3)")
    piv = t13.pivot_table(index="feature_set", columns=["metric", "K"], values="val_acc").reset_index()
    piv.columns = ["feature_set"] + [f"{m[:3]} K={k}" for m, k in piv.columns[1:]]
    chosen = t13[t13["chosen"]][["feature_set", "K", "metric", "val_acc", "test_acc"]].rename(columns={"K": "chosen K", "metric": "chosen metric", "val_acc": "VAL acc", "test_acc": "TEST acc (once)"})
    r.table(piv.merge(chosen, on="feature_set"), "1.3: VAL accuracy per (K, distance) and the chosen setting with its single TEST evaluation.", float_fmt="{:.3f}", font_pt=7)
    r.figure("fig_1_val_acc_vs_K_euclidean", "VAL accuracy versus K for every feature set, Euclidean distance.", note="With Euclidean distance the backbone stays near 88 to 90% for every K, while HOG and pooled HOG lose accuracy as K grows. ALL improves up to K = 9, because voting averages out part of the noise added by the handcrafted columns.")
    r.figure("fig_1_val_acc_vs_K_cosine", "VAL accuracy versus K for every feature set, cosine distance.", note="At its best K every feature set scores higher here than with Euclidean distance. The largest gains are for HOG (8.7% to 14.4%) and ALL (60.2% to 66.0%). HOG-type features prefer K = 3, whereas BoVW, GLCM and ALL keep improving up to K = 15.")
    cos_sets = [fs for fs, c in knn_choice.items() if c["metric"] == "cosine"]
    euc_sets = [fs for fs, c in knn_choice.items() if c["metric"] == "euclidean"]
    r.p(
        f"Interpretation. Cosine distance was chosen for {', '.join(cos_sets) or 'no feature set'} and Euclidean for {', '.join(euc_sets) or 'no feature set'}. "
        "Cosine compares directions and ignores the overall vector length, which suits features that are histograms or embeddings whose magnitude carries little class "
        "information. The advantage is largest for the high-dimensional sets (HOG, ALL, all handcrafted) and only one to two points for colour, LBP, GLCM and the backbone, where Euclidean is nearly as good. "
        "The best K depends on the features: K = 3 to 5 for HOG, pooled HOG, colour and the backbone, and K = 15 for noisy sets such as BoVW, GLCM and ALL, where a larger vote averages out bad neighbours. "
        "K = 15 is the edge of the grid, so an even larger K might help those three sets."
    )

    r.h2("6.4 Feature selection (Table 1.4)")
    cols = ["k", "selection_seconds", "val_acc_1nn", "test_acc_1nn", "knn_setting", "val_acc_knn", "test_acc_knn", "test_f1_knn", "n_handcrafted", "n_backbone", "n_bovw", "n_colour", "n_lbp", "n_glcm", "n_hog", "n_phog"]
    short14 = {"selection_seconds": "sel. s", "val_acc_1nn": "1-NN VAL", "test_acc_1nn": "1-NN TEST", "knn_setting": "K-NN", "val_acc_knn": "K-NN VAL", "test_acc_knn": "K-NN TEST", "test_f1_knn": "K-NN F1", "n_handcrafted": "hand", "n_backbone": "back", "n_bovw": "bovw", "n_colour": "col", "n_lbp": "lbp", "n_glcm": "glcm", "n_hog": "hog", "n_phog": "phog"}
    r.table(t14[cols].rename(columns=short14), f"1.4: mRMR on ALL for k in {{20, 50, 100}}; classifier = K-NN setting chosen for ALL (K={knn_choice['all']['K']}, {knn_choice['all']['metric']}); chosen k = {mrmr['chosen_k']}.", float_fmt="{:.3f}", font_pt=7)
    r.figure("fig_1_val_acc_vs_k_mrmr", "VAL accuracy versus the number of mRMR-selected features.", note="Accuracy rises quickly from 20 to 50 features and then flattens: K-NN gains 7 points from k = 20 to 50 but less than half a point from 50 to 100. A set of 50 to 100 columns therefore holds most of the class information.")
    top = pd.DataFrame(mrmr["selected"][str(mrmr["chosen_k"])][:15])[["rank", "name", "family", "relevance_F"]]
    r.table(top, f"1.4b: first 15 features selected by mRMR (k={mrmr['chosen_k']}) with their F-statistic relevance.", float_fmt="{:.1f}", note="All 15 are backbone dimensions. The order does not follow the F-statistic strictly (rank 2 has a lower F than ranks 8 and 9), which shows the redundancy penalty at work: a slightly weaker but less redundant feature is taken first.")
    r.p(
        f"Interpretation. mRMR reduces ALL from {fd['n_features']} to {mrmr['chosen_k']} columns and the K-NN accuracy goes from {fmt_pct(all_row['test_acc_knn'])} (ALL) to "
        f"{fmt_pct(mr_best['test_acc_knn'])} on TEST, i.e. selection removes the noisy handcrafted dimensions that dragged ALL below the backbone alone. "
        f"The selected set is dominated by backbone dimensions ({int(mr_best['n_backbone'])}/{mrmr['chosen_k']}); "
        + (
            "the handcrafted features that survive are " + ", ".join(f"{f} ({int(mr_best['n_' + f])})" for f in ("colour", "lbp", "glcm", "hog", "phog") if mr_best["n_" + f] > 0) + ". "
            if any(mr_best["n_" + f] > 0 for f in ("colour", "lbp", "glcm", "hog", "phog"))
            else "no handcrafted or BoVW column has a high enough F-statistic to enter the ranking before the backbone dimensions, so none is selected at any k. "
        )
        + "The F-statistic relevance favours features whose class means differ strongly relative to their within-class spread; on TRAIN even the weakest of the 384 backbone "
        "dimensions has a higher F than the best handcrafted or BoVW column (26.7, an LBP bin). Inside the backbone the redundancy penalty matters: only 7 of the first 20 selected features are also among the 20 with the highest F. "
        "Selection takes under one second for every k; it grows with k because each greedy step computes the correlations with the newly added feature."
    )

    r.h2("6.5 Cost (Table 1.5)")
    cost = t15.drop(columns="hardware").copy()
    cost["n_features"] = cost["n_features"].map(lambda v: "" if pd.isna(v) else str(int(v)))
    cost["item"] = cost["item"].str.replace(" (mean over feature sets)", "", regex=False)
    cost = cost.rename(columns={"n_features": "features", "extraction_ms_per_image": "extraction ms/image", "feature_matrix_MB_all_splits": "memory MB (all splits)", "selection_seconds": "selection s", "predict_ms_per_image": "prediction ms/image"})
    r.table(cost, f"1.5: extraction time and memory per method, mRMR selection time per k, and K-NN prediction time per K (mean over feature sets). Hardware for every row: {t15['hardware'].iloc[0]}.", float_fmt="{:.3f}", font_pt=8)
    r.figure("fig_1_accuracy_vs_cost", "TEST accuracy versus cost (extraction + prediction ms per image) for every Milestone 1 configuration.", note="The backbone is alone in the good corner: the highest accuracy at the lowest cost. The mRMR points are plotted with the full extraction cost of ALL (48 ms); because only backbone columns were selected, a deployed version would need only the 4 ms backbone pass.")
    bb_cost = t15[t15["item"] == "features: backbone"].iloc[0]
    hc_cost = t15[t15["item"] == "features: handcrafted"].iloc[0]
    r.p(
        f"Interpretation. The backbone costs {bb_cost['extraction_ms_per_image']:.1f} ms per image on the GPU and {int(bb_cost['n_features'])} floats of storage, against "
        f"{hc_cost['extraction_ms_per_image']:.1f} ms of single-core CPU time and {int(hc_cost['n_features'])} floats for the handcrafted set, so it is both the most accurate and one of the cheapest "
        "representations at prediction time (K-NN time is linear in the feature count). BoVW takes 11.8 ms per image, almost all of it SIFT detection, and colour statistics are the slowest single handcrafted family. "
        "mRMR adds a one-off selection cost but makes every later prediction cheaper. Prediction time barely depends on K because the distance matrix dominates."
    )

    # ------------------------------------------------------------------ discussion
    r.h1("7. Discussion")
    r.bullets(
        [
            f"What worked: the frozen DeiT-S embedding with cosine K-NN ({fmt_pct(bb_row['test_acc_knn'])} TEST) and mRMR on ALL ({fmt_pct(mr_best['test_acc_knn'])}); the from-scratch descriptors behave as expected on the unit tests and their figures, and the one-change-at-a-time preprocessing study isolates each step's effect.",
            f"What did not: handcrafted features alone stay far below the backbone ({fmt_pct(hc_row['test_acc_knn'])}) because breed is a fine-grained, pose- and background-sensitive label; BoVW ({fmt_pct(bovw_row['test_acc_knn'])}) suffers from the small vocabulary and the loss of spatial layout; naive concatenation (ALL) is hurt by dimensionality.",
            "Accuracy versus cost: the backbone wins on both axes at inference time; its only cost is the one-off GPU pass and the dependence on pretrained weights. Handcrafted features are cheap to store but expensive to compute in pure NumPy (about 33 ms per image, with colour statistics the slowest family).",
            "Limitations: nearest-neighbour classifiers cannot reweight dimensions, so they are especially sensitive to irrelevant features; our preprocessing search is greedy (one change from the baseline, no combinations); per-image times are measured on one laptop and depend on the implementation language; K-NN ties and the choice of tie-break rule can move results by a few images.",
        ]
    )

    # ------------------------------------------------------------------ contributions
    r.h1("8. Individual contributions")
    r.contributions("1.7", ai_reference=11)
    r.references(
        [
            "Ain Shams University, CSE480 Machine Vision, project description, Fall 2026.",
            "O. M. Parkhi, A. Vedaldi, A. Zisserman and C. V. Jawahar, \"Cats and dogs,\" CVPR, 2012.",
            "T. Ojala, M. Pietikainen and T. Maenpaa, \"Multiresolution gray-scale and rotation invariant texture classification with local binary patterns,\" IEEE TPAMI, 24(7), 2002.",
            "R. M. Haralick, K. Shanmugam and I. Dinstein, \"Textural features for image classification,\" IEEE Trans. SMC, 3(6), 1973.",
            "N. Dalal and B. Triggs, \"Histograms of oriented gradients for human detection,\" CVPR, 2005.",
            "H. Touvron et al., \"Training data-efficient image transformers and distillation through attention,\" ICML, 2021.",
            "D. G. Lowe, \"Distinctive image features from scale-invariant keypoints,\" IJCV, 60(2), 2004.",
            "G. Csurka et al., \"Visual categorization with bags of keypoints,\" ECCV Workshop on Statistical Learning in Computer Vision, 2004.",
            "C. Ding and H. Peng, \"Minimum redundancy feature selection from microarray gene expression data,\" J. Bioinformatics and Computational Biology, 3(2), 2005.",
            "mrmr_selection, Python package, version 0.2.8.",
            "AI assistance: Claude (Anthropic) was used for code and report preparation.",
        ]
    )

    docx, pdf = r.save("milestone1_report")
    print("written", docx, pdf)


if __name__ == "__main__":
    main()
