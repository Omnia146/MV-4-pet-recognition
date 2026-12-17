"""Milestone 2, step 2: random search (<= 30 trials) over >= 5 hyper-parameters for the best classifier (Table 2.4)."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import torch

from cse480 import viz
from cse480.config import CHECKPOINTS_DIR, SEED, seed_everything
from cse480.data import class_names
from cse480.pipeline import load_json, save_json, save_table
from cse480.training import TrainConfig, evaluate, train

SPACE = {
    "lr": ("loguniform", 3e-5, 1e-3),
    "weight_decay": ("loguniform", 1e-3, 0.2),
    "batch_size": ("choice", [16, 32]),
    "dropout": ("uniform", 0.0, 0.5),
    "label_smoothing": ("choice", [0.0, 0.05, 0.1, 0.2]),
    "aug_strength": ("uniform", 0.0, 1.5),
    "freeze_stages": ("choice", [0, 1, 2, 3]),
}


def sample(rng: np.random.Generator) -> dict:
    hp = {}
    for k, spec in SPACE.items():
        kind = spec[0]
        if kind == "loguniform":
            hp[k] = float(np.exp(rng.uniform(np.log(spec[1]), np.log(spec[2]))))
        elif kind == "uniform":
            hp[k] = float(rng.uniform(spec[1], spec[2]))
        else:
            hp[k] = spec[1][rng.integers(len(spec[1]))]
            hp[k] = int(hp[k]) if isinstance(hp[k], (int, np.integer)) else float(hp[k])
    return hp


def main(n_trials: int = 30, model_name: str | None = None) -> None:
    seed_everything(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = model_name or load_json("m2_classifiers_summary")["best_on_val"]
    rng = np.random.default_rng(SEED)
    rows, best = [], None
    for t in range(n_trials):
        hp = sample(rng)
        cfg = TrainConfig(model=model_name, epochs=10, patience=3, **hp)
        model, res = train(cfg, device, None)
        rows.append({"trial": t, **hp, "val_acc": res.best_val_acc, "best_epoch": res.best_epoch, "epochs_run": res.epochs_run, "train_seconds": res.train_seconds})
        save_table(pd.DataFrame(rows), "table_2_4_random_search")
        print(f"trial {t:2d} val {res.best_val_acc:.4f}  {hp}")
        if best is None or res.best_val_acc > best[1].best_val_acc:
            best = (model, res, t)
            torch.save({"config": cfg.to_dict(), "state_dict": model.state_dict(), "best_val_acc": res.best_val_acc}, CHECKPOINTS_DIR / f"m2_{model_name}_tuned.pt")
        else:
            del model
        torch.cuda.empty_cache()
    model, res, t = best
    test = evaluate(model, "test", device=device)
    val = evaluate(model, "val", device=device)
    df = pd.DataFrame(rows)
    df["chosen"] = df["trial"] == t
    df["test_acc"] = np.where(df["chosen"], test["accuracy"], np.nan)
    df["test_f1"] = np.where(df["chosen"], test["macro_f1"], np.nan)
    save_table(df, "table_2_4_random_search")
    np.save(f"results/tables/confusion_m2_{model_name}_tuned_test.npy", test["confusion"])
    viz.confusion(test["confusion"], class_names(), f"fig_2_confusion_{model_name}_tuned", title=f"{model_name} tuned, TEST")
    viz.curves(res.history, f"fig_2_curves_{model_name}_tuned", title=f"{model_name} tuned (trial {t})")
    for hp in SPACE:
        _scatter(df, hp)
    save_json({"model": model_name, "chosen_trial": t, "config": res.config.to_dict(), "val": {"accuracy": val["accuracy"], "macro_f1": val["macro_f1"]}, "test": {"accuracy": test["accuracy"], "macro_f1": test["macro_f1"], "inference_ms_per_image": test["inference_ms_per_image"]}, "search_space": {k: list(v) if isinstance(v, tuple) else v for k, v in SPACE.items()}, "stats": res.stats, "train_seconds": res.train_seconds}, "m2_random_search_summary")


def _scatter(df: pd.DataFrame, hp: str) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.scatter(df[hp], df["val_acc"], s=25, c=np.where(df["chosen"], "#C44E52", "#4C72B0"))
    if hp in ("lr", "weight_decay"):
        ax.set_xscale("log")
    ax.set_xlabel(hp)
    ax.set_ylabel("VAL accuracy")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"results/figures/fig_2_val_acc_vs_{hp}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 30, sys.argv[2] if len(sys.argv) > 2 else None)
