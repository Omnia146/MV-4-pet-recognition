# CSE480 Machine Vision Project (Fall 2026) - Oxford-IIIT Pet

Ain Shams University, Faculty of Engineering, Mechatronics Department.

Two milestones on the Oxford-IIIT Pet dataset (37 breeds, 7,349 images, trimap masks):

- **Milestone 1**: handcrafted features (colour stats, LBP, GLCM, HOG), a frozen ViT backbone,
  Bag of Visual Words, mRMR feature selection, and 1-NN / K-NN written from scratch in NumPy.
- **Milestone 2**: fine-tuning three ImageNet classifiers (CNN, transformer, one more), random-search
  hyper-parameter tuning, semantic segmentation (trimap, 3 classes) and instance segmentation (Mask R-CNN).

## Layout

| Folder | Contents |
|---|---|
| `src/cse480/` | all library code (preprocessing, descriptors, backbone, bovw, selection, knn, training loops, seg) |
| `tests/` | pytest unit tests for every from-scratch function |
| `features/` | cached feature matrices (`.npy`) + labels + `feature_dictionary.json` |
| `splits/` | `train.txt`, `val.txt`, `test.txt` index files (fixed, stratified) |
| `results/tables/` | every required table as CSV |
| `results/figures/` | every required figure as PNG |
| `notebooks/` | demonstration notebook that reproduces one table in a few minutes |
| `report/` | Milestone 1 and Milestone 2 reports as PDF |
| `scripts/` | environment setup and end-to-end run scripts |
| `data/` | dataset download location (git-ignored) |
| `checkpoints/` | trained models (git-ignored) |

## Setup

```powershell
.\scripts\setup_env.ps1
```

## Protocol (applies everywhere)

- Official `trainval` split into TRAIN / VAL, stratified by breed; official `test` is TEST.
- Everything (scalers, vocabularies, mRMR, classifiers) is fitted on TRAIN only. VAL picks settings. TEST is evaluated once.
- Global seed `42` for NumPy, Python `random`, and PyTorch.
- Hardware: AMD Ryzen 7 4800H, 16 GB RAM, NVIDIA RTX 3050 Ti Laptop (4 GB VRAM).

See `docs/REQUIREMENTS_CHECKLIST.md` for the full spec-to-deliverable mapping.
