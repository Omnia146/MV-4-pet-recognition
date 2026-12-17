"""Milestone 2, step 1: fine-tune three classifiers with one shared recipe (Table 2.1).

Per model at most 8 trials: we use a small shared grid of 4 (learning rate x frozen
stages) and keep the best on VAL. The best model's VAL result is then evaluated once on
TEST. The random search of Table 2.4 is in m2_02.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import torch

from cse480 import viz
from cse480.config import CHECKPOINTS_DIR, SEED, hardware_description, seed_everything
from cse480.data import class_names
from cse480.pipeline import load_json, save_json, save_table
from cse480.training import MODEL_NAMES, TrainConfig, build_image_cache, evaluate, train

TRIALS = [{"lr": 3e-4, "freeze_stages": 2}, {"lr": 1e-4, "freeze_stages": 2}, {"lr": 3e-4, "freeze_stages": 0}, {"lr": 1e-4, "freeze_stages": 0}]
BATCH = 32


def main(models=MODEL_NAMES) -> None:
    seed_everything(SEED)
    build_image_cache()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    names = class_names()
    rows, trial_rows = [], []
    for name in models:
        best = None
        for t, hp in enumerate(TRIALS):
            cfg = TrainConfig(model=name, batch_size=BATCH, **hp)
            model, res = train(cfg, device, CHECKPOINTS_DIR / f"m2_{name}_trial{t}.pt")
            trial_rows.append({"model": name, "trial": t, **hp, "best_val_acc": res.best_val_acc, "best_epoch": res.best_epoch, "epochs_run": res.epochs_run, "train_seconds": res.train_seconds})
            save_table(pd.DataFrame(trial_rows), "table_2_1_trials")
            viz.curves(res.history, f"fig_2_curves_{name}_trial{t}", title=f"{name} trial {t}: lr={hp['lr']} freeze={hp['freeze_stages']}")
            if best is None or res.best_val_acc > best[1].best_val_acc:
                best = (model, res, t)
            else:
                del model
            torch.cuda.empty_cache()
        model, res, t = best
        val = evaluate(model, "val", device=device)
        test = evaluate(model, "test", device=device)
        torch.save({"config": res.config.to_dict(), "state_dict": model.state_dict(), "best_val_acc": res.best_val_acc}, CHECKPOINTS_DIR / f"m2_{name}_best.pt")
        np.save(f"results/tables/confusion_m2_{name}_test.npy", test["confusion"])
        viz.confusion(test["confusion"], names, f"fig_2_confusion_{name}", title=f"{name} fine-tuned, TEST")
        viz.curves(res.history, f"fig_2_curves_{name}_best", title=f"{name} best trial ({t})")
        rows.append({
            "model": name, "trial": t, "lr": res.config.lr, "freeze_stages": res.config.freeze_stages,
            "val_acc": val["accuracy"], "val_f1": val["macro_f1"], "test_acc": test["accuracy"], "test_f1": test["macro_f1"],
            **res.stats, "train_seconds": res.train_seconds, "epochs_run": res.epochs_run, "best_epoch": res.best_epoch,
            "inference_ms_per_image": test["inference_ms_per_image"],
        })
        print(f"== {name}: val {val['accuracy']:.4f} test {test['accuracy']:.4f} f1 {test['macro_f1']:.4f}  {res.stats}")
        save_table(pd.DataFrame(rows), "table_2_1_classifiers")
        del model
        torch.cuda.empty_cache()

    # add the best Milestone 1 K-NN row for comparison
    t12 = pd.read_csv("results/tables/table_1_2_feature_sets.csv")
    k = t12.iloc[int(t12["val_acc_knn"].idxmax())]
    rows.append({"model": f"M1 K-NN ({k['feature_set']}, K={int(k['knn_K'])} {k['knn_metric']})", "val_acc": k["val_acc_knn"], "val_f1": k["val_f1_knn"], "test_acc": k["test_acc_knn"], "test_f1": k["test_f1_knn"], "parameters": 0, "size_MB": np.nan})
    df = pd.DataFrame(rows)
    save_table(df, "table_2_1_classifiers")
    shared = TrainConfig().to_dict()
    save_json({"shared_recipe": {k: v for k, v in shared.items() if k not in ("model", "lr", "freeze_stages")}, "trials_per_model": TRIALS, "hardware": hardware_description(), "best_on_val": df.iloc[:len(models)].sort_values("val_acc", ascending=False).iloc[0]["model"]}, "m2_classifiers_summary")


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or MODEL_NAMES)
