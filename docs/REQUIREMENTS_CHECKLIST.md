# Requirements checklist (from "Project Description_Fall 26.pdf")

Every line maps to a spec item. Tick when the code, the result file, and the report paragraph exist.

## Data and splits
- [x] Download Oxford-IIIT Pet (images + trimaps) via `torchvision.datasets.OxfordIIITPet`
- [x] Split official trainval -> TRAIN / VAL, stratified by breed (seeded); official test -> TEST
- [x] Save `splits/train.txt`, `splits/val.txt`, `splits/test.txt`; state sizes in the report
- [x] Nothing fitted on VAL or TEST; TEST evaluated once per final setting

## Milestone 1

### Preprocessing (from scratch, one change at a time, descriptor + 1-NN fixed)
- [x] Mean, Gaussian, median filters (own kernels; library convolution allowed)
- [x] Histogram equalisation and contrast stretching (own histogram code)
- [x] Per-image intensity normalisation (library grey / HSV conversion allowed)
- [x] Resize comparison 128x128 / 96x96 / 64x64
- [x] Figures: example images + histograms before/after each step; 1-NN VAL accuracy per change
- [x] Table 1.1: VAL accuracy, feature count, time per image; final config chosen by VAL accuracy

### Method 1: handcrafted descriptors (separate, tested functions; no skimage.feature.*)
- [x] Family A colour: mean/std/skew/kurtosis per RGB + HSV channel; per-RGB-channel histogram (choose bins); hue histogram (choose bins)
- [x] Family B texture: uniform LBP histogram full image + grid of cells (choose R, P, grid); GLCM contrast/homogeneity/energy/correlation/entropy (choose distances, angles)
- [x] Family C gradients: HOG with block normalisation (choose cell, block, bins); pooled lower-dim HOG
- [x] Figures: colour + LBP histograms and GLCM stats for a few breeds; HOG / LBP visualisations

### Method 2: frozen pretrained ViT backbone
- [x] One ImageNet ViT (timm/torchvision), 224x224, ImageNet normalisation, no classifier head, one vector per image
- [x] Cache to disk once; state network + weights in report

### Method 3: Bag of Visual Words
- [x] SIFT keypoints + descriptors (OpenCV allowed); keypoint visualisation figure
- [x] k-means vocabulary on TRAIN descriptors subsample (<= 200 per image); vocab size chosen on VAL from {100, 200, 500}
- [x] Nearest-word assignment, L1-normalised histogram

### Feature matrix and dictionary
- [x] `.npy` matrices + labels for TRAIN/VAL/TEST, for each method and for ALL (concatenated)
- [x] `feature_dictionary.json`: per column index, name, method, how computed, preprocessing, resolution; schema described in report
- [x] Extraction time per image per method recorded

### mRMR feature selection (library)
- [x] `mrmr_selection.mrmr_classif`; report package, version, relevance/redundancy measures, difference vs ratio
- [x] Fit on TRAIN only, applied to ALL; k chosen on VAL from {20, 50, 100}; original values fed to classifier
- [x] Table 1.4: VAL + TEST accuracy with chosen K-NN setting, selection time, selected features per method
- [x] Figure: VAL accuracy vs k

### Nearest-neighbour classifiers (NumPy only)
- [x] Standardise with TRAIN statistics; vectorised distances (loop over test images OK, pairs not)
- [x] 1-NN Euclidean
- [x] K-NN majority vote, ties broken by nearest neighbour; Euclidean + cosine
- [x] Grid search on VAL: K in {3, 5, 9, 15} x {Euclidean, cosine}, per feature set
- [x] Table 1.3: VAL accuracy per setting, chosen setting, TEST once; discussion of which distance suits which set
- [x] Figure: VAL accuracy vs K per feature set

### Table 1.2 feature sets
- [x] Colour, LBP, GLCM, HOG, pooled HOG, all handcrafted, Backbone, BoVW, ALL
- [x] Feature count, 1-NN + tuned K-NN accuracy and macro-F1 on VAL and TEST, confusion matrices

### Table 1.5 cost
- [x] Per method: extraction time, memory; mRMR per k: selection time; K-NN per K: prediction time per image; hardware

## Milestone 2 (PyTorch; own training/eval loops)

### Advanced classifiers (224x224, 37 classes)
- [x] CNN (ResNet-50 or EfficientNet-B0)
- [x] Transformer (Swin-Tiny / ViT-B/16 / DeiT-S)
- [x] Third of choice (ConvNeXt-Tiny)
- [x] Same augmentation, loss, optimiser, epoch budget, early stopping on VAL for all three; <= 8 trials each
- [x] Report params, size, training time, inference time; compare with best M1 K-NN
- [x] Architecture block diagrams (frozen backbone, 3 classifiers, semantic, instance): in/out sizes, params, pretrained/frozen/fine-tuned/new layers, head
- [x] Table 2.1 + confusion matrices + training/validation curves

### Hyper-parameter tuning (best classifier only)
- [x] >= 5 hyper-parameters, random search <= 30 trials on VAL
- [x] Table 2.4: every trial, chosen setting, TEST accuracy + macro-F1 once
- [x] Figure: VAL accuracy vs each tuned hyper-parameter

### Semantic segmentation (3 trimap classes)
- [x] Encoder-decoder (U-Net with pretrained encoder / DeepLabV3 / SegFormer); 256x256, nearest for masks
- [x] Pixel-wise cross-entropy; LR + epochs chosen on VAL
- [x] Table 2.2: mean IoU, per-class IoU, pixel accuracy on VAL + TEST, training + inference time
- [x] Figure: predictions next to ground truth; curves

### Instance segmentation (Mask R-CNN, torchvision, COCO-pretrained)
- [x] Targets from trimap: pet mask (state whether border merged), box from mask, 1 class + background
- [x] Built-in multi-task loss; LR + epochs chosen on VAL
- [x] Table 2.3: box AP + mask AP at 0.5 and 0.5:0.95 on VAL + TEST (pycocotools/torchmetrics), inference time
- [x] Pet-class IoU comparison with the semantic model on the same TEST images, with examples

### Cross-milestone
- [x] Figure: accuracy vs cost for every configuration of both milestones

## Submission
- [x] Repo: `src/`, `tests/`, `features/`, `results/`, `notebooks/`, `report/`; tags `m1-final`, `m2-final`
- [x] Report PDF per milestone in `report/` with sections: Summary (1 page), Data and splits, Methods, Network architectures, Protocol, Results (each table/figure + one paragraph), Discussion, Individual contributions
- [x] Demonstration notebook reproducing one table in a few minutes
- [x] Cover page and member names in both reports (report/team.json)
- [ ] Individual contributions: draft split in report/team.json; each member confirms or corrects their row, then set contributions_confirmed to true and re-run the report scripts


