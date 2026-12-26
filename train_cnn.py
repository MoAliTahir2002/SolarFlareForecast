"""Step 2 (needs data/cache/cnn_inputs.npz from extract_features.py): the CNN.

    python train_cnn.py

For each of three seeds and each of the five region folds, a network is
trained on the other four folds. A sixth of those regions is set aside to
decide when to stop. Every training sample is then predicted by the one
network that never saw its region, and every test sample by the average of
the five fold networks. Only scores are written; test labels are never used.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit

from src import cnn
from src.data import load_features, region_folds
from src.models import SEEDS

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--out", default=str(ROOT / "results" / "cnn_predictions.csv.gz"))
    args = parser.parse_args()
    torch.set_num_threads(1)

    table = load_features()
    cache = np.load(ROOT / "data" / "cache" / "cnn_inputs.npz")
    assert list(cache["id"]) == list(table["id"]), "cache and feature table are out of step"
    x = cnn.to_tensor(cache["x"])
    is_train = (table["split"] == "training").to_numpy()
    train_idx = np.flatnonzero(is_train)
    test_idx = np.flatnonzero(~is_train)
    regions = table["region"].to_numpy()[train_idx]
    # Labels of the training samples only.
    y = torch.tensor(table["y"].to_numpy()[train_idx], dtype=torch.float32)
    f = torch.tensor(table["log_flux"].to_numpy()[train_idx], dtype=torch.float32)
    fold = region_folds(regions, y.numpy().astype(int))
    x_train, x_test = x[train_idx], x[test_idx]

    rows, log, t0 = [], [], time.time()
    for seed in args.seeds:
        oof = np.full((len(train_idx), 2), np.nan)
        test = np.zeros((len(test_idx), 2))
        for k in range(fold.max() + 1):
            outer = np.flatnonzero(fold != k)
            inner = GroupShuffleSplit(n_splits=1, test_size=1 / 6, random_state=seed)
            fit_i, val_i = next(inner.split(outer, groups=regions[outer]))
            fit_i, val_i = outer[fit_i], outer[val_i]
            model, history = cnn.fit(x_train[fit_i], y[fit_i], f[fit_i], x_train[val_i], y[val_i], f[val_i],
                                     seed=seed * 10 + k, max_epochs=args.max_epochs)
            held = np.flatnonzero(fold == k)
            oof[held] = np.column_stack(cnn.split_outputs(cnn.predict(model, x_train[held])))
            test += np.column_stack(cnn.split_outputs(cnn.predict(model, x_test))) / (fold.max() + 1)
            log.append({"seed": seed, "fold": k, "epochs": len(history), "best_epoch": int(np.argmin(history)) + 1,
                        "best_val_loss": min(history), "elapsed_s": round(time.time() - t0)})
            print(log[-1], flush=True)
        for idx, out in ((train_idx, oof), (test_idx, test)):
            rows.append(pd.DataFrame({"id": table["id"].to_numpy()[idx], "seed": seed,
                                      "score": out[:, 0], "log_flux_pred": out[:, 1]}))
    pd.concat(rows).to_csv(args.out, index=False, float_format="%.5f")
    params = sum(p.numel() for p in cnn.SmallCNN(x.shape[1]).parameters())
    info = {"parameters": params, "channels": [str(c) for c in cache["channels"]], "input_size": int(x.shape[-1]),
            "seeds": args.seeds, "runtime_s": round(time.time() - t0), "torch": torch.__version__, "folds": log}
    Path(args.out).with_name("cnn_training_log.json").write_text(json.dumps(info, indent=1))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
