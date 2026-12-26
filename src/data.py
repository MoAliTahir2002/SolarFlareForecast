"""Load the extracted feature table and define labels and splits."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
FEATURES_FILE = ROOT / "data" / "features.csv.gz"
M_CLASS_FLUX = 1e-5       # W/m2
N_FOLDS = 5
META = ["id", "split", "region", "window_start", "peak_flux"]


def load_features(path=FEATURES_FILE):
    table = pd.read_csv(path, parse_dates=["window_start"])
    table["y"] = (table["peak_flux"] >= M_CLASS_FLUX).astype(int)
    table["log_flux"] = np.log10(table["peak_flux"])
    return table


def feature_columns(table):
    return [c for c in table.columns if c not in META + ["y", "log_flux"]]


def region_folds(regions, y, n_folds=N_FOLDS, seed=0):
    """Fold number for every sample such that no active region is split.

    Folds are also balanced for the share of events, which matters when only
    about one region in nine ever produces one.
    """
    regions = np.asarray(regions)
    fold = np.full(len(regions), -1)
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, held_out) in enumerate(splitter.split(np.zeros(len(regions)), y, groups=regions)):
        fold[held_out] = k
    return fold


def dry_run_split(table, share=0.15, seed=123):
    """Carve a stand-in test set out of the training regions.

    Used to exercise the test stage of the pipeline without touching the
    official test set.
    """
    train = table[table["split"] == "training"].copy()
    regions = np.sort(train["region"].unique())
    rng = np.random.default_rng(seed)
    held = rng.choice(regions, int(round(share * len(regions))), replace=False)
    train.loc[train["region"].isin(held), "split"] = "test"
    return train.reset_index(drop=True)
