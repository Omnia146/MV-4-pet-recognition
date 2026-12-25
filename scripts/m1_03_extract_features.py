"""Milestone 1, step 3: extract and cache every feature set for TRAIN / VAL / TEST.

Writes features/<method>_<split>_{X,y}.npy for colour, lbp, glcm, hog, phog, handcrafted,
backbone, bovw and all, plus <method>_meta.json and feature_dictionary.json.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from cse480 import backbone as bb
from cse480 import bovw, viz
from cse480.config import FEATURES_DIR, NUM_CLASSES, SEED, hardware_description, seed_everything
from cse480.data import class_names, load_image, load_split
from cse480.descriptors import colour, texture
from cse480.descriptors.gradients import hog_image
from cse480.descriptors.handcrafted import FAMILIES, HandcraftedParams, family_descriptions, family_names
from cse480.features_io import make_entries, save_feature_dictionary, save_matrix, save_meta
from cse480.knn import Standardiser, knn_predict
from cse480.metrics import accuracy
from cse480.pipeline import extract_handcrafted_split, load_json, save_json, save_table
from cse480.preprocessing import PreprocessConfig, preprocess, resize, to_gray

SPLITS = ("train", "val", "test")
VOCAB_SIZES = (100, 200, 500)
MAX_DESC_PER_IMAGE = 200


def chosen_preprocessing() -> PreprocessConfig:
    c = load_json("preprocessing_choice")["config"]
    return PreprocessConfig(c["filter"], c["contrast"], bool(c["normalise"]), int(c["size"]))


def _cached(method: str, key: str | None = None) -> bool:
    """True when the matrices and meta of ``method`` already exist (and match the preprocessing key)."""
    from cse480.features_io import load_meta

    if not all((FEATURES_DIR / f"{method}_{s}_{a}.npy").exists() for s in SPLITS for a in ("X", "y")) or not (FEATURES_DIR / f"{method}_meta.json").exists():
        return False
    return key is None or load_meta(method).get("preprocessing_key") == key


def extract_handcrafted(cfg: PreprocessConfig, params: HandcraftedParams) -> dict:
    meta = {"preprocessing": cfg.describe(), "preprocessing_key": cfg.key(), "resolution": f"{cfg.size}x{cfg.size}", "params": params.to_dict()}
    if _cached("handcrafted", cfg.key()):
        print("handcrafted: cached")
        from cse480.features_io import load_meta

        return load_meta("handcrafted")
    times = {}
    for split in SPLITS:
        X, y, per_image = extract_handcrafted_split(split, cfg, params)
        for f in FAMILIES:
            save_matrix(f, split, X[f], y)
        save_matrix("handcrafted", split, np.concatenate([X[f] for f in FAMILIES], axis=1), y)
        if split == "train":
            times = per_image
        print(f"handcrafted {split}: {sum(X[f].shape[1] for f in FAMILIES)} features")
    meta["seconds_per_image"] = {k: float(v) for k, v in times.items()}
    fn = family_names(params)
    for f in FAMILIES:
        save_meta(f, {**meta, "n_features": len(fn[f]), "seconds_per_image_family": float(times[f]) + float(times["preprocess"])})
    save_meta("handcrafted", {**meta, "n_features": sum(len(fn[f]) for f in FAMILIES)})
    return meta


def extract_backbone() -> dict:
    import torch

    if _cached("backbone"):
        print("backbone: cached")
        from cse480.features_io import load_meta

        return load_meta("backbone")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = bb.load_backbone(device)
    info = bb.backbone_info(model)
    t_per_image = {}
    for split in SPLITS:
        ids, y = load_split(split)
        X, t = bb.extract_features(model, ids, load_image, batch_size=64, device=device)
        save_matrix("backbone", split, X, y)
        t_per_image[split] = t
        print(f"backbone {split}: {X.shape}  {1000 * t:.2f} ms/img")
    meta = {**info, "device": device, "seconds_per_image": t_per_image["train"], "preprocessing": "resize 224x224, ImageNet mean/std", "resolution": "224x224", "n_features": bb.EMBED_DIM}
    save_meta("backbone", meta)
    return meta


def extract_bovw() -> dict:
    tmp = FEATURES_DIR / "_tmp"
    tmp.mkdir(exist_ok=True)
    descs: dict[str, list[np.ndarray]] = {}
    sift_time = {}
    for split in SPLITS:
        ids, _ = load_split(split)
        t0 = time.perf_counter()
        descs[split] = [bovw.sift_descriptors(to_gray(resize(load_image(i), 224)))[1] for i in ids]
        sift_time[split] = (time.perf_counter() - t0) / len(ids)
        print(f"sift {split}: {np.mean([len(d) for d in descs[split]]):.0f} keypoints/img, {1000 * sift_time[split]:.1f} ms/img")

    rng = np.random.default_rng(SEED)
    sample = []
    for d in descs["train"]:
        if len(d) > MAX_DESC_PER_IMAGE:
            d = d[rng.choice(len(d), MAX_DESC_PER_IMAGE, replace=False)]
        sample.append(d)
    sample = np.concatenate(sample)
    print("vocabulary training descriptors:", sample.shape)

    ytr, yva = load_split("train")[1], load_split("val")[1]
    rows, cache = [], {}
    for k in VOCAB_SIZES:
        t0 = time.perf_counter()
        vocab = bovw.build_vocabulary(sample, k)
        t_vocab = time.perf_counter() - t0
        t0 = time.perf_counter()
        Xtr = np.stack([bovw.encode(d, vocab) for d in descs["train"]])
        t_enc = (time.perf_counter() - t0) / len(Xtr)
        Xva = np.stack([bovw.encode(d, vocab) for d in descs["val"]])
        s = Standardiser().fit(Xtr)
        acc = accuracy(yva, knn_predict(s.transform(Xtr), ytr, s.transform(Xva), k=1, n_classes=NUM_CLASSES))
        rows.append({"vocab_size": k, "val_acc_1nn": acc, "kmeans_seconds": t_vocab, "encode_ms_per_image": 1000 * t_enc})
        cache[k] = (vocab, Xtr, Xva, t_enc)
        print(f"bovw k={k}: val 1-NN acc={acc:.4f}  kmeans {t_vocab:.1f}s")
    df = pd.DataFrame(rows)
    save_table(df, "table_1_2b_bovw_vocab")
    best_k = int(df.iloc[int(df["val_acc_1nn"].idxmax())]["vocab_size"])
    vocab, Xtr, Xva, t_enc = cache[best_k]
    np.save(FEATURES_DIR / "bovw_vocabulary.npy", vocab)
    save_matrix("bovw", "train", Xtr, ytr)
    save_matrix("bovw", "val", Xva, yva)
    Xte = np.stack([bovw.encode(d, vocab) for d in descs["test"]])
    save_matrix("bovw", "test", Xte, load_split("test")[1])
    meta = {
        "detector": "OpenCV SIFT (cv2.SIFT_create, default settings) on 224x224 grey",
        "vocabulary_size": best_k,
        "vocab_sizes_tried": list(VOCAB_SIZES),
        "max_descriptors_per_image_for_kmeans": MAX_DESC_PER_IMAGE,
        "kmeans": "our own NumPy k-means (k-means++ seeding, Lloyd iterations, n_init 3, at most 100 iterations, at most 200,000 descriptors, seed 42), fitted on TRAIN descriptors only",
        "encoding": "nearest word by Euclidean distance, L1-normalised histogram",
        "seconds_per_image": sift_time["train"] + t_enc,
        "sift_seconds_per_image": sift_time["train"],
        "encode_seconds_per_image": t_enc,
        "preprocessing": "resize 224x224, greyscale",
        "resolution": "224x224",
        "n_features": best_k,
    }
    save_meta("bovw", meta)
    return meta


def build_all_and_dictionary(cfg: PreprocessConfig, params: HandcraftedParams, bovw_meta: dict, bb_meta: dict) -> None:
    fn = family_names(params)
    desc = family_descriptions(params)
    entries = []
    res = f"{cfg.size}x{cfg.size}"
    for f in FAMILIES:
        comp = colour.describe(**params.colour) if f == "colour" else desc[f]
        entries += make_entries(fn[f], "handcrafted", f, comp, cfg.describe(), res, start_index=len(entries))
    entries += make_entries(
        [f"backbone_deit_s_dim{i}" for i in range(bb.EMBED_DIM)], "backbone", "backbone",
        f"{bb_meta['network']}: class-token embedding dimension (frozen, ImageNet-1k weights)", bb_meta["preprocessing"], "224x224", start_index=len(entries),
    )
    k = bovw_meta["vocabulary_size"]
    entries += make_entries(
        bovw.names(k), "bovw", "bovw", f"L1-normalised frequency of SIFT descriptors assigned to visual word (k-means vocabulary of {k})",
        bovw_meta["preprocessing"], "224x224", start_index=len(entries),
    )
    save_feature_dictionary(entries)
    for split in SPLITS:
        parts, y = [], None
        for m in ("handcrafted", "backbone", "bovw"):
            X, y = np.load(FEATURES_DIR / f"{m}_{split}_X.npy"), np.load(FEATURES_DIR / f"{m}_{split}_y.npy")
            parts.append(X)
        X_all = np.concatenate(parts, axis=1)
        assert X_all.shape[1] == len(entries)
        save_matrix("all", split, X_all, y)
    save_meta("all", {"n_features": len(entries), "composition": {"handcrafted": sum(len(fn[f]) for f in FAMILIES), "backbone": bb.EMBED_DIM, "bovw": k}})
    print("ALL features:", len(entries))


def descriptor_figures(cfg: PreprocessConfig, params: HandcraftedParams) -> None:
    """Colour / LBP histograms, GLCM statistics, HOG / LBP / keypoint visualisations for a few breeds."""
    ids, labels = load_split("train")
    names = class_names()
    picks = []
    for target in ("Abyssinian", "Bengal", "pug", "samoyed", "Sphynx"):
        for i, l in zip(ids, labels):
            if i.rsplit("_", 1)[0] == target:
                picks.append((i, names[l]))
                break
    rows_hist, glcm_rows, vis = [], [], []
    for image_id, breed in picks:
        img = preprocess(load_image(image_id), cfg)
        gray = to_gray(img)
        cv = colour.extract(img, **params.colour)
        hsv_hist = cv[-params.colour["hue_bins"]:]
        rgb_hist = cv[24 : 24 + 3 * params.colour["rgb_bins"]]
        lbp = texture.lbp_features(gray, **params.lbp)[: texture.n_lbp_bins(params.lbp["P"])]
        rows_hist.append((breed, [("image", img), ("RGB hist (R|G|B)", rgb_hist), ("hue hist", hsv_hist), ("uniform LBP hist", lbp)]))
        g = texture.glcm_features(gray, **params.glcm)
        glcm_rows.append({"breed": breed, "image": image_id, **{n: float(v) for n, v in zip(texture.glcm_names(**params.glcm), g)}})
        codes = texture.lbp_codes(gray, params.lbp["P"], params.lbp["R"])
        hog_img = hog_image(gray, params.hog["cells_per_side"], params.hog["bins"])
        g224 = to_gray(resize(load_image(image_id), 224))
        kps, _ = bovw.sift_descriptors(g224, 100)
        import cv2

        kp_img = cv2.drawKeypoints(cv2.cvtColor(g224, cv2.COLOR_GRAY2RGB), kps, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        vis += [(f"{breed}", img), (f"{breed} LBP codes", (codes / 255.0 * 255).astype(np.uint8)), (f"{breed} HOG", hog_img), (f"{breed} SIFT ({len(kps)} strongest)", kp_img)]
    viz.histogram_panels(rows_hist, "fig_1_colour_lbp_histograms", title="colour and LBP histograms for different breeds")
    save_table(pd.DataFrame(glcm_rows), "fig_1_glcm_statistics_examples")
    viz.image_grid(vis, "fig_1_hog_lbp_keypoints", ncols=4, cmap="gray", title="LBP, HOG and SIFT keypoint visualisations")


def main() -> None:
    seed_everything(SEED)
    cfg = chosen_preprocessing()
    params = HandcraftedParams()
    print("preprocessing:", cfg.describe())
    hc_meta = extract_handcrafted(cfg, params)
    bb_meta = extract_backbone()
    bovw_meta = extract_bovw()
    build_all_and_dictionary(cfg, params, bovw_meta, bb_meta)
    descriptor_figures(cfg, params)
    save_json({"hardware": hardware_description(), "handcrafted": hc_meta, "backbone": bb_meta, "bovw": bovw_meta}, "extraction_summary")


if __name__ == "__main__":
    main()
