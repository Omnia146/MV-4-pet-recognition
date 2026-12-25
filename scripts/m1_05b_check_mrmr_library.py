"""Check our NumPy mRMR against the mrmr_selection library on the real TRAIN matrix.

The laptop that ran the experiments could not load the library, so Table 1.4 used
cse480.selection.mrmr_fcq. Run this on any machine where the library loads; it writes
results/tables/mrmr_library_check.json, which the Milestone 1 report then quotes.
"""

from __future__ import annotations

from cse480.features_io import load_feature_dictionary, load_matrix
from cse480.pipeline import load_json, save_json
from cse480.selection import library_available, run_mrmr


def main() -> None:
    ok, version = library_available()
    if not ok:
        raise SystemExit(f"mrmr_selection cannot be loaded here: {version}")
    X, y = load_matrix("all", "train")
    names = [e["name"] for e in load_feature_dictionary()["features"]]
    saved = load_json("mrmr_selection")["selected"]
    result = {"package": "mrmr_selection", "version": version, "per_k": {}}
    for k, entries in saved.items():
        library, _, _, _ = run_mrmr(X, y, names, int(k))
        ours = [e["index"] for e in entries]
        result["per_k"][k] = {"common_features": len(set(library) & set(ours)), "same_order": library == ours}
        print(k, result["per_k"][k])
    result["identical"] = all(r["same_order"] for r in result["per_k"].values())
    save_json(result, "mrmr_library_check")


if __name__ == "__main__":
    main()
