"""The tabular models and the probability calibration step."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

MAGNETIC_FEATURES = [
    "mag_unsigned_last", "mag_strong_area_last", "mag_grad_mean_last",
    "pil_length_last", "pil_flux_last",
]
BOOSTING_GRID = [
    {"max_depth": 2, "max_iter": 150},
    {"max_depth": 2, "max_iter": 300},
    {"max_depth": 3, "max_iter": 150},
    {"max_depth": 3, "max_iter": 300},
]
SEEDS = (0, 1, 2)
EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def _prepare():
    # All five magnetic features are non negative and right skewed.
    return [SimpleImputer(strategy="median"), FunctionTransformer(np.log1p), StandardScaler()]


def magnetic_logistic():
    return make_pipeline(*_prepare(), LogisticRegression(alpha=1.0, max_iter=1000))


def magnetic_ridge():
    return make_pipeline(*_prepare(), Ridge(alpha=1.0))


def boosting_classifier(seed, max_depth=3, max_iter=150):
    return HistGradientBoostingClassifier(
        max_depth=max_depth, max_iter=max_iter, learning_rate=0.05, l2_regularization=1.0,
        min_samples_leaf=40, max_features=0.5, early_stopping=False, random_state=seed)


def boosting_regressor(seed, max_depth=3, max_iter=150):
    return HistGradientBoostingRegressor(
        loss="absolute_error", max_depth=max_depth, max_iter=max_iter, learning_rate=0.05,
        l2_regularization=1.0, min_samples_leaf=40, max_features=0.5, early_stopping=False,
        random_state=seed)


def out_of_fold(make_model, x, y, fold, proba=True):
    """Predict every training sample from a model that never saw its region."""
    out = np.full(len(y), np.nan)
    models = []
    for k in np.unique(fold):
        held = fold == k
        model = make_model().fit(x[~held], y[~held])
        out[held] = model.predict_proba(x[held])[:, 1] if proba else model.predict(x[held])
        models.append(model)
    return out, models


class PlattCalibrator:
    """Map a raw score to a probability with a one variable logistic fit.

    Fitted on out of fold scores from the training regions, so the
    probabilities are calibrated to the training share of events.
    """

    def fit(self, score, y):
        self.model = LogisticRegression(alpha=1e-6, max_iter=1000).fit(np.asarray(score).reshape(-1, 1), y)
        return self

    def predict(self, score):
        return self.model.predict_proba(np.asarray(score).reshape(-1, 1))[:, 1]


def shift_prior(p, rate_from, rate_to):
    """Re-express probabilities for a population with a different event rate.

    Assumes the images of flaring and of quiet regions look the same in both
    populations and only their mix differs. The odds are then multiplied by
    the ratio of the new prior odds to the old.
    """
    factor = (rate_to / (1 - rate_to)) / (rate_from / (1 - rate_from))
    odds = np.asarray(p, dtype=float) / (1 - np.clip(p, 0, 1 - EPS)) * factor
    return odds / (1 + odds)
