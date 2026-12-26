import numpy as np
import pytest

from src import decision
from src import metrics as M
from src.data import FEATURES_FILE, dry_run_split, feature_columns, load_features, region_folds
from src.features import (assign_slot, readable_name, continuum_features, feature_groups, inversion_line_mask,
                          magnetogram_features, summarise_steps, to_gauss)
from src.models import PlattCalibrator, logit, shift_prior
from src.requirements import meets, verify


# ---------------------------------------------------------------- splitting by region

def test_folds_never_split_a_region():
    rng = np.random.default_rng(0)
    regions = rng.integers(0, 120, 1500)
    y = (regions % 9 == 0) & (rng.random(1500) < 0.5)
    fold = region_folds(regions, y.astype(int))
    assert set(fold) == {0, 1, 2, 3, 4}
    for r in np.unique(regions):
        assert len(set(fold[regions == r])) == 1
    # every fold holds some events
    assert all(y[fold == k].sum() > 0 for k in range(5))


def test_folds_are_repeatable():
    regions = np.repeat(np.arange(50), 4)
    y = (regions % 5 == 0).astype(int)
    assert np.array_equal(region_folds(regions, y), region_folds(regions, y))


# ---------------------------------------------------------------- skill scores

def test_contingency_and_scores_by_hand():
    y = np.array([1] * 10 + [0] * 90)
    warn = np.array([1] * 8 + [0] * 2 + [1] * 18 + [0] * 72)
    c = M.contingency(y, warn)
    assert c == (8, 2, 18, 72)
    assert M.recall(*c) == pytest.approx(0.8)
    assert M.false_alarm_rate(*c) == pytest.approx(0.2)
    assert M.tss(*c) == pytest.approx(0.6)
    assert M.precision(*c) == pytest.approx(8 / 26)
    assert M.accuracy(*c) == pytest.approx(0.8)
    # Heidke: (correct - expected by chance) / (n - expected by chance)
    expected = (26 * 10 + 74 * 90) / 100
    assert M.hss(*c) == pytest.approx((80 - expected) / (100 - expected))


def test_perfect_never_and_random_forecasts():
    y = np.array([1, 0, 0, 1, 0, 0, 0, 0])
    assert M.tss(*M.contingency(y, y)) == 1.0
    assert M.hss(*M.contingency(y, y)) == 1.0
    never = M.contingency(y, np.zeros(8))
    assert M.tss(*never) == 0.0
    assert M.accuracy(*never) == 0.75        # high accuracy, no skill
    assert M.tss(*M.contingency(y, np.ones(8))) == 0.0


def test_tss_does_not_depend_on_event_rate():
    y = np.array([1] * 10 + [0] * 90)
    warn = np.array([1] * 8 + [0] * 2 + [1] * 18 + [0] * 72)
    more_events = np.r_[np.arange(10).repeat(5), np.arange(10, 100)]   # events counted five times
    assert M.tss(*M.contingency(y[more_events], warn[more_events])) == pytest.approx(0.6)
    assert M.precision(*M.contingency(y[more_events], warn[more_events])) > 8 / 26


def test_brier_and_skill():
    y = np.array([1, 0, 0, 0])
    assert M.brier(y, np.array([1, 0, 0, 0])) == 0.0
    assert M.brier(y, np.full(4, 0.25)) == pytest.approx(0.1875)
    assert M.brier_skill(y, np.full(4, 0.25), 0.25) == pytest.approx(0.0)
    assert M.brier_skill(y, y, 0.25) == 1.0
    assert M.brier_skill(y, np.full(4, 0.9), 0.25) < 0


def test_best_tss_threshold_matches_brute_force():
    rng = np.random.default_rng(1)
    y = rng.random(400) < 0.1
    p = np.round(np.clip(0.1 + 0.25 * y + 0.15 * rng.standard_normal(400), 0, 1), 2)
    brute = max(np.unique(p), key=lambda t: (M.threshold_metrics(y, p, t)["tss"], -t))
    assert M.best_tss_threshold(y, p) == pytest.approx(brute)


def test_region_bootstrap_resamples_whole_regions():
    regions = np.repeat(np.arange(30), 5)
    seen = []
    M.region_bootstrap(regions, lambda i: seen.append(i) or 0.0, n_boot=20, seed=0)
    for i in seen:
        counts = np.bincount(regions[i], minlength=30)
        assert len(i) == 150 and np.all(counts % 5 == 0)
    values = np.repeat(np.random.default_rng(0).normal(size=30), 5)
    lo, hi = M.region_bootstrap(regions, lambda i: values[i].mean(), n_boot=300, seed=0)
    assert lo < values.mean() < hi


def test_reliability_curve_counts():
    rows = M.reliability_curve([0, 1, 1, 0], [0.05, 0.15, 0.9, 0.95], np.array([0, 0.1, 0.5, 1.0]))
    assert [r[4] for r in rows] == [1, 1, 2]
    assert rows[2][3] == 0.5


# ---------------------------------------------------------------- cost loss

def test_cost_loss_reference_points():
    y = np.array([1] * 2 + [0] * 8)           # event rate 0.2
    a = 0.1
    assert decision.mean_expense(y, np.ones(10), a) == pytest.approx(0.1)
    assert decision.mean_expense(y, np.zeros(10), a) == pytest.approx(0.2)
    assert decision.mean_expense(y, y, a) == pytest.approx(0.02)
    assert decision.relative_value(y, y, a) == pytest.approx(1.0)
    assert decision.relative_value(y, np.ones(10), a) == pytest.approx(0.0)       # always protect is the cheaper blind policy
    assert decision.relative_value(y, np.zeros(10), a) < 0
    assert decision.relative_value(y, np.zeros(10), 0.5) == pytest.approx(0.0)    # never protect is cheaper when C/L > rate


def test_cost_loss_value_by_hand():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    act = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])    # one hit, one miss, one false alarm
    a = 0.1
    expense = (2 * 0.1 + 1) / 10
    assert decision.mean_expense(y, act, a) == pytest.approx(expense)
    assert decision.relative_value(y, act, a) == pytest.approx((0.1 - expense) / (0.1 - 0.02))


def test_value_peaks_near_event_rate_for_calibrated_forecast():
    rng = np.random.default_rng(0)
    p = rng.beta(0.5, 2.0, 20000)
    y = rng.random(20000) < p
    ratios = np.array([0.02, 0.05, 0.1, 0.2, 0.4, 0.7])
    v = decision.value_curve(y, p, ratios)
    assert np.all(v > 0)
    assert ratios[np.argmax(v)] == 0.2      # the event rate of this sample is 0.2


# ---------------------------------------------------------------- probabilities

def test_shift_prior():
    assert shift_prior(0.5, 0.1, 0.1) == pytest.approx(0.5)
    assert shift_prior(0.1, 0.1, 0.3) == pytest.approx(0.3)     # the base rate maps to the new base rate
    assert shift_prior(0.2, 0.1, 0.3) > 0.2


def test_platt_calibration_recovers_event_rate():
    rng = np.random.default_rng(0)
    y = rng.random(5000) < 0.1
    score = 3.0 * y + rng.standard_normal(5000)
    p = PlattCalibrator().fit(score, y).predict(score)
    assert p.mean() == pytest.approx(y.mean(), abs=0.01)
    assert np.all(np.diff(p[np.argsort(score)]) >= 0)
    assert logit(0.5) == pytest.approx(0.0)


# ---------------------------------------------------------------- image features

def bipole(separation):
    img = np.full((256, 256), 128, dtype=np.uint8)
    yy, xx = np.mgrid[:256, :256]
    img[(yy - 128) ** 2 + (xx - 128 + separation) ** 2 < 20 ** 2] = 255
    img[(yy - 128) ** 2 + (xx - 128 - separation) ** 2 < 20 ** 2] = 0
    return img


def test_to_gauss_range():
    assert to_gauss(0) == pytest.approx(-250)
    assert to_gauss(255) == pytest.approx(250)
    assert abs(to_gauss(128)) < 1.0


def test_quiet_magnetogram_has_no_signal():
    f = magnetogram_features(np.full((256, 256), 128, dtype=np.uint8))
    assert f["mag_unsigned"] == 0 and f["mag_strong_area"] == 0 and f["pil_length"] == 0 and f["pil_flux"] == 0


def test_bipole_features():
    close, far = magnetogram_features(bipole(21)), magnetogram_features(bipole(60))
    area = np.pi * 20 ** 2 * 2 / 256 ** 2
    assert close["mag_strong_area"] == pytest.approx(area, rel=0.03)
    assert close["mag_imbalance"] < 0.02                       # balanced polarities
    assert close["mag_unsigned"] == pytest.approx(far["mag_unsigned"], rel=0.01)
    assert close["pil_length"] > 0 and far["pil_length"] == 0  # the line appears only when the polarities touch
    assert inversion_line_mask(to_gauss(bipole(60))).sum() == 0
    single = np.full((256, 256), 128, dtype=np.uint8)
    single[100:140, 100:140] = 255
    assert magnetogram_features(single)["mag_imbalance"] == pytest.approx(1.0)


def test_continuum_spot_area():
    img = np.full((256, 256), 200, dtype=np.uint8)
    img[:64, :64] = 150        # penumbra
    img[:16, :16] = 60         # umbra
    f = continuum_features(img)
    assert f["cont_dark_area"] == pytest.approx(1 / 16)
    assert f["cont_umbra_area"] == pytest.approx(1 / 256)
    assert f["cont_off_disc"] == 0


def test_time_slots_and_summary():
    assert [assign_slot(m) for m in (720, 300, 90, 10, 12, 500)] == [0, 1, 2, 3, 3, None]
    row = summarise_steps([{"a": 1.0, "x_p99": 5.0}, {}, {"a": 4.0, "x_p99": 9.0}, {"x_p99": 7.0}])
    assert row["a_last"] == 4.0 and row["a_delta"] == 3.0
    assert row["x_p99_last"] == 7.0 and row["x_p99_delta"] == 2.0 and row["x_p99_tmax"] == 9.0
    assert np.isnan(summarise_steps([{"a": 1.0}, {}, {}, {}])["a_delta"])


# ---------------------------------------------------------------- requirements

def test_requirement_verdicts():
    assert meets(0.5, "at least", 0.5) and not meets(0.49, "at least", 0.5)
    assert meets(0.2, "at most", 0.2) and not meets(0.0, "above", 0.0)
    spec = {"requirements": [{"id": "R1", "measure": "tss", "comparison": "at least", "threshold": 0.5}]}
    assert verify(spec, {"tss": 0.4})["verdict"].tolist() == ["Fail"]


# ---------------------------------------------------------------- the committed feature table

@pytest.fixture(scope="module")
def table():
    if not FEATURES_FILE.exists():
        pytest.skip("feature table not built")
    return load_features()


def test_feature_table_matches_dataset(table):
    train, test = table[table["split"] == "training"], table[table["split"] == "test"]
    assert (len(train), len(test)) == (8336, 886)
    assert (train["y"].sum(), test["y"].sum()) == (514, 176)
    assert (train["region"].nunique(), test["region"].nunique()) == (1091, 91)
    assert not set(train["region"]) & set(test["region"])
    assert table["id"].is_unique
    assert all(i.startswith(f"{r}_") for i, r in zip(table["id"], table["region"]))


def test_feature_values_are_plausible(table):
    cols = feature_columns(table)
    assert "peak_flux" not in cols and "y" not in cols and "log_flux" not in cols and "region" not in cols
    assert table["mag_unsigned_last"].dropna().between(0, 250).all()
    for c in ("mag_strong_area_last", "mag_imbalance_last", "cont_off_disc_last"):
        assert table[c].dropna().between(0, 1).all()
    aia = table[[c for c in cols if c.startswith("aia") and c.endswith("_last")]].to_numpy()
    assert np.nanmin(aia) >= 0 and np.nanmax(aia) <= 255
    assert table["mag_unsigned_last"].isna().mean() < 0.01
    assert sum(len(v) for v in feature_groups(cols).values()) == len(cols)
    assert all(readable_name(c) for c in cols)
    assert readable_name("aia94_p99_tmax") == "AIA 94 brightest 1%, maximum over 12 h"


def test_dry_run_split_uses_training_regions_only(table):
    d = dry_run_split(table)
    assert len(d) == 8336
    assert not set(d.loc[d["split"] == "test", "region"]) & set(d.loc[d["split"] == "training", "region"])
    official_test = set(table.loc[table["split"] == "test", "region"])
    assert not set(d["region"]) & official_test
