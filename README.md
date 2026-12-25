# CSE480 Machine Vision Project (Fall 2026) - Oxford-IIIT Pet

Ain Shams University, Faculty of Engineering, Mechatronics Department.

**Team PawSight (No. 6):** Nouran Mohamed Shaker, Omnia Raafat Sweed Awad Abo Sweed, Seif Hosny Ahmed Alsaid, Hany Rafat Talaat Beshir.
Submitted to Dr Hossam Eldin Hassan and Eng. Sara Abdelaziz.

Two milestones on the Oxford-IIIT Pet dataset (37 breeds, 7,349 images, trimap masks):

- **Milestone 1** (tag `m1-final`): handcrafted features (colour stats, LBP, GLCM, HOG) written from scratch, a frozen
  DeiT-S backbone, Bag of Visual Words (SIFT + k-means), mRMR feature selection, and 1-NN / K-NN in pure NumPy.
- **Milestone 2** (tag `m2-final`): fine-tuning ResNet-50, Swin-Tiny and ConvNeXt-Tiny with one shared recipe, a 30-trial
  random search on the best one, U-Net (ResNet-34 encoder) trimap segmentation, and a fine-tuned Mask R-CNN.

## Headline results (TEST, evaluated once)

| Model | Accuracy / metric |
|---|---|
| Best handcrafted features + K-NN | 11.4 % |
| Frozen DeiT-S + cosine K-NN (K=5) | 89.7 % |
| mRMR k=100 on ALL + K-NN | 87.4 % |
| ResNet-50 / Swin-T / ConvNeXt-T fine-tuned | 92.9 % / 93.2 % / 94.1 % |
| ConvNeXt-T after random search | 94.2 % (macro-F1 0.941) |
| U-Net ResNet-34, trimap | mean IoU 0.808 (pet 0.885, bg 0.939, border 0.602), pixel acc 93.4 % |
| Mask R-CNN R50-FPN, pet class | box AP50 0.988 / AP 0.838, mask AP50 0.987 / AP 0.769 |

Full tables and figures are in `results/`, the reports in `report/`.

## Layout

| Folder | Contents |
|---|---|
| `src/cse480/` | library code: preprocessing, descriptors, backbone, bovw, clustering, selection, knn, metrics, training, segmentation, instance, viz, diagrams, report |
| `tests/` | pytest unit tests for every from-scratch function (`python -m pytest`) |
| `features/` | cached feature matrices (`<method>_<split>_X.npy`, `_y.npy`), `<method>_meta.json`, `feature_dictionary.json`, BoVW vocabulary |
| `splits/` | `train.txt`, `val.txt`, `test.txt` index files (2944 / 736 / 3669, stratified by breed, seed 42) |
| `results/tables/` | every required table as CSV plus JSON summaries and confusion matrices |
| `results/figures/` | every required figure as PNG (architecture diagrams are `fig_arch_*`) |
| `notebooks/` | `demo_reproduce_table_1_2.ipynb` reproduces Table 1.2 from the cached features in about 10 s |
| `report/` | `milestone1_report.pdf`, `milestone2_report.pdf` (+ .docx), `team.json` (cover page details, members and contributions) and `assets/` (cover logos) |
| `scripts/` | `m1_01` .. `m1_06`, `m2_01` .. `m2_06`, `report_m1`, `report_m2`, `run_m1.ps1`, `run_m2.ps1`, `setup_env.ps1` |
| `data/` | dataset (git-ignored) |
| `checkpoints/` | trained models (git-ignored) |

## Setup and reproduction

```powershell
.\scripts\setup_env.ps1          # venv + PyTorch CUDA + requirements + this package (see note on long paths inside)
.\scripts\run_m1.ps1             # ~30 min on a laptop: splits -> preprocessing study -> features -> K-NN -> mRMR -> cost -> report
.\scripts\run_m2.ps1             # ~6 h on an RTX 3050 Ti: classifiers -> random search -> U-Net -> Mask R-CNN -> report
```

The cover page and the contributions table are filled from `report/team.json`. After editing it, re-run `scripts/report_m1.py` and
`scripts/report_m2.py` to refresh the reports.

## Protocol (applies everywhere)

- Everything (scalers, vocabularies, mRMR, classifiers, networks) is fitted on TRAIN only. VAL picks settings. TEST is evaluated once.
- Global seed 42 for Python, NumPy and PyTorch.
- Hardware: AMD Ryzen 7 4800H, 16 GB RAM, NVIDIA RTX 3050 Ti Laptop (4 GB VRAM), Windows 11, Python 3.14, torch 2.11 cu128.

## Notes on this machine

- Windows Application Control blocks scikit-learn's compiled extensions (and the `jupyter-*.exe` launchers), so k-means,
  the stratified split and the mRMR criterion have in-house NumPy implementations (`cse480.clustering`, `cse480.data.stratified_split`,
  `cse480.selection.mrmr_fcq`). `cse480.selection.run_mrmr` uses the `mrmr_selection` library whenever it can be imported and
  records which implementation produced the result. Run notebooks with `python -m nbconvert --execute`.
- The library was later run on a second computer: it selects exactly the same features in the same order for k = 20, 50 and 100
  (`scripts/m1_05b_check_mrmr_library.py`, result in `results/tables/mrmr_library_check.json`).
- The repository must live in a short path: pip cannot install into a deep folder on Windows without long-path support.

See `docs/REQUIREMENTS_CHECKLIST.md` for the spec-to-deliverable mapping.
