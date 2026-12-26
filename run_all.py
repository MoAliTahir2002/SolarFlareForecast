"""Reproduce every table and figure in the README from data/features.csv.gz.

    python run_all.py              cross validation, then the official test set
    python run_all.py --stage cv   cross validation on the training regions only
    python run_all.py --dry-run    whole pipeline with a stand-in test set carved
                                   out of the training regions (results_dryrun/)

The test stage refuses to run unless requirements/requirements.json exists.
The CNN scores come from train_cnn.py and the image thumbnails for the case
figure from --data-root; both are optional separate steps.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

# One thread is enough here, and it keeps the run polite on a shared machine.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src import decision, plots, requirements
from src import metrics as M
from src.data import dry_run_split, feature_columns, load_features, region_folds
from src.features import feature_groups, readable_name
from src.models import (BOOSTING_GRID, MAGNETIC_FEATURES, SEEDS, PlattCalibrator, boosting_classifier,
                        boosting_regressor, logit, magnetic_logistic, magnetic_ridge, out_of_fold, shift_prior)

ROOT = Path(__file__).resolve().parent
CLIM, LOGI, BOOST, CNN = "Climatology", "Magnetic logistic", "Gradient boosting", "Small CNN"
COST_RATIOS = np.round(np.geomspace(0.01, 0.9, 40), 4)
EXAMPLE_COST, EXAMPLE_LOSS = 20_000, 200_000        # illustrative pounds
RELIABILITY_EDGES = np.array([0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0])


def log_loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def nested_threshold_tss(y, p, fold):
    """TSS where each fold is warned with a threshold chosen on the other folds."""
    warn = np.zeros(len(y), dtype=bool)
    for k in np.unique(fold):
        held = fold == k
        warn[held] = p[held] >= M.best_tss_threshold(y[~held], p[~held])
    return warn


def calibrate(oof_score, y, test_score=None):
    cal = PlattCalibrator().fit(logit(oof_score), y)
    return cal.predict(logit(oof_score)), (None if test_score is None else cal.predict(logit(test_score)))


def probability_measures(y, p, train_rate, threshold):
    out = M.threshold_metrics(y, p, threshold)
    out.update(brier=M.brier(y, p), bss_train_clim=M.brier_skill(y, p, train_rate),
               bss_sample_clim=M.brier_skill(y, p, y.mean()), mean_forecast=float(np.mean(p)))
    if 0 < y.sum() < len(y) and np.ptp(p) > 0:
        out.update(avg_precision=average_precision_score(y, p), roc_auc=roc_auc_score(y, p))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["cv", "test"], default="test")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--data-root", default=None, help="SDOBenchmark folder, to refresh the case thumbnails")
    args = parser.parse_args()
    t0 = time.time()
    suffix = "_dryrun" if args.dry_run else ""
    res, fig = ROOT / f"results{suffix}", ROOT / f"figures{suffix}"
    res.mkdir(exist_ok=True)
    fig.mkdir(exist_ok=True)

    table = load_features()
    if args.dry_run:
        table = dry_run_split(table)
    cols = feature_columns(table)
    train = table[table["split"] == "training"].reset_index(drop=True)
    test = table[table["split"] == "test"].reset_index(drop=True)
    y, f, regions = train["y"].to_numpy(), train["log_flux"].to_numpy(), train["region"].to_numpy()
    fold = region_folds(regions, y)
    x_all, x_mag = train[cols].to_numpy(), train[MAGNETIC_FEATURES].to_numpy()
    rate = float(y.mean())

    # ------------------------------------------------------------------ data summary
    summary = []
    for name, part in (("Training", train), ("Test", test)):
        ever = part.groupby("region")["y"].max()
        summary.append({
            "set": name, "samples": len(part), "active_regions": part["region"].nunique(),
            "m_plus_samples": int(part["y"].sum()), "m_plus_share": part["y"].mean(),
            "regions_with_m_plus": int(ever.sum()),
            "quiet_label_share": float((part["peak_flux"] <= 1e-9).mean()),
            "c85_to_c99_in_m_plus": int(((part["peak_flux"] >= 1e-5) & (part["peak_flux"] < 1.17e-5)).sum()),
            "samples_with_4_steps": int((part["n_steps"] == 4).sum()),
            "flagged_images": int(part["n_flagged"].sum()),
        })
    pd.DataFrame(summary).to_csv(res / "data_summary.csv", index=False)

    # ------------------------------------------------------------------ cross validation
    # Climatology inside cross validation: the event rate of the other folds.
    oof_raw = {CLIM: np.array([y[fold != k].mean() for k in fold])}
    oof_seed = {}
    oof_raw[LOGI], _ = out_of_fold(magnetic_logistic, x_mag, y, fold)

    grid_rows = []
    for g in BOOSTING_GRID:
        p, _ = out_of_fold(lambda: boosting_classifier(0, **g), x_all, y, fold)
        grid_rows.append({**g, "cv_log_loss": log_loss(y, p), "cv_roc_auc": roc_auc_score(y, p)})
    grid = pd.DataFrame(grid_rows)
    grid.to_csv(res / "boosting_grid.csv", index=False)
    best = BOOSTING_GRID[int(grid["cv_log_loss"].idxmin())]
    fold_models = None
    oof_seed[BOOST] = []
    for seed in SEEDS:
        p, models = out_of_fold(lambda: boosting_classifier(seed, **best), x_all, y, fold)
        oof_seed[BOOST].append(p)
        fold_models = fold_models or models
    oof_raw[BOOST] = np.mean(oof_seed[BOOST], axis=0)

    cnn_file = ROOT / "results" / "cnn_predictions.csv.gz"
    have_cnn = cnn_file.exists() and not args.dry_run
    if have_cnn:
        cnn = pd.read_csv(cnn_file)
        cnn_seeds = sorted(cnn["seed"].unique())
        by_seed = {s: cnn[cnn["seed"] == s].set_index("id") for s in cnn_seeds}
        sig = lambda z: 1 / (1 + np.exp(-z))
        oof_seed[CNN] = [sig(by_seed[s].loc[train["id"], "score"].to_numpy()) for s in cnn_seeds]
        oof_raw[CNN] = sig(np.mean([logit(p) for p in oof_seed[CNN]], axis=0))
    names = [CLIM, LOGI, BOOST] + ([CNN] if have_cnn else [])

    # Regression of log10 peak flux, scored by mean absolute error.
    reg_oof = {"Best constant (training median)": np.array([np.median(f[fold != k]) for k in fold])}
    reg_oof[LOGI.replace("logistic", "ridge")], _ = out_of_fold(magnetic_ridge, x_mag, f, fold, proba=False)
    reg_oof[BOOST] = np.mean([out_of_fold(lambda: boosting_regressor(s, **best), x_all, f, fold, proba=False)[0]
                              for s in SEEDS], axis=0)
    if have_cnn:
        reg_oof[CNN] = np.mean([by_seed[s].loc[train["id"], "log_flux_pred"].to_numpy() for s in cnn_seeds], axis=0)

    oof, threshold, cv_rows = {}, {}, []
    for name in names:
        if name == CLIM:
            oof[name], threshold[name] = oof_raw[name], 1.0
            warn = np.zeros(len(y), dtype=bool)
        else:
            oof[name], _ = calibrate(oof_raw[name], y)
            threshold[name] = M.best_tss_threshold(y, oof[name])
            warn = nested_threshold_tss(y, oof[name], fold)
        c = M.contingency(y, warn)
        row = {"model": name, "threshold": threshold[name], "tss": M.tss(*c), "hss": M.hss(*c),
               "precision": M.precision(*c), "recall": M.recall(*c), "false_alarm_rate": M.false_alarm_rate(*c),
               "accuracy": M.accuracy(*c), "brier": M.brier(y, oof[name]),
               "bss_train_clim": M.brier_skill(y, oof[name], oof_raw[CLIM])}
        if name != CLIM:
            row.update(avg_precision=average_precision_score(y, oof[name]), roc_auc=roc_auc_score(y, oof[name]))
            lo, hi = M.region_bootstrap(regions, lambda i: M.tss(*M.contingency(y[i], warn[i])), args.n_boot)
            row.update(tss_ci_low=lo, tss_ci_high=hi)
            if name in oof_seed:
                per_seed = [M.tss(*M.contingency(y, nested_threshold_tss(y, calibrate(p, y)[0], fold)))
                            for p in oof_seed[name]]
                row["tss_seed_sd"] = float(np.std(per_seed, ddof=1))
        cv_rows.append(row)
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(res / "cv_summary.csv", index=False)
    reg_cv = pd.DataFrame([{"model": k, "cv_mae_log10": float(np.mean(np.abs(v - f)))} for k, v in reg_oof.items()])
    reg_cv.to_csv(res / "cv_regression.csv", index=False)
    learned = cv[cv["model"] != CLIM]
    working = learned.loc[learned["tss"].idxmax(), "model"]
    choice = {"working_model": working, "rule": "highest cross validated TSS on the training regions",
              "boosting_settings": best, "warning_threshold": threshold[working], "training_event_rate": rate}
    (res / "model_choice.json").write_text(json.dumps(choice, indent=1))
    print(cv.round(3).to_string(index=False))
    print(reg_cv.round(3).to_string(index=False))
    print(f"working model: {working}, threshold {threshold[working]:.3f}  ({time.time() - t0:.0f} s)")

    # Which features the boosted model leans on: permutation importance on the
    # held out folds of the training regions (no test data involved).
    imp_single, imp_group = permutation_importance(fold_models, x_all, y, fold, cols)
    imp_single.to_csv(res / "importance_features.csv", index=False)
    imp_group.to_csv(res / "importance_groups.csv", index=False)
    logistic_full = magnetic_logistic().fit(x_mag, y)
    pd.DataFrame({"feature": MAGNETIC_FEATURES, "standardised_coefficient": logistic_full[-1].coef_[0]}
                 ).to_csv(res / "logistic_coefficients.csv", index=False)

    if args.stage == "cv":
        print("cross validation stage finished; no model was scored on the test set")
        return

    # ------------------------------------------------------------------ test stage
    req_file = requirements.REQUIREMENTS_FILE
    if not req_file.exists():
        raise SystemExit("requirements/requirements.json must be written before the test set is evaluated")
    spec = requirements.load()
    yt, ft, regions_t = test["y"].to_numpy(), test["log_flux"].to_numpy(), test["region"].to_numpy()
    xt_all, xt_mag = test[cols].to_numpy(), test[MAGNETIC_FEATURES].to_numpy()
    test_rate = float(yt.mean())

    raw_t, seed_t = {CLIM: np.full(len(yt), rate)}, {}
    raw_t[LOGI] = logistic_full.predict_proba(xt_mag)[:, 1]
    seed_t[BOOST] = [boosting_classifier(s, **best).fit(x_all, y).predict_proba(xt_all)[:, 1] for s in SEEDS]
    raw_t[BOOST] = np.mean(seed_t[BOOST], axis=0)
    reg_t = {"Best constant (training median)": np.full(len(ft), np.median(f)),
             LOGI.replace("logistic", "ridge"): magnetic_ridge().fit(x_mag, f).predict(xt_mag),
             BOOST: np.mean([boosting_regressor(s, **best).fit(x_all, f).predict(xt_all) for s in SEEDS], axis=0)}
    if have_cnn:
        seed_t[CNN] = [sig(by_seed[s].loc[test["id"], "score"].to_numpy()) for s in cnn_seeds]
        raw_t[CNN] = sig(np.mean([logit(p) for p in seed_t[CNN]], axis=0))
        reg_t[CNN] = np.mean([by_seed[s].loc[test["id"], "log_flux_pred"].to_numpy() for s in cnn_seeds], axis=0)

    prob, rows, shift_rows = {}, [], []
    for name in names:
        prob[name] = raw_t[name] if name == CLIM else calibrate(oof_raw[name], y, raw_t[name])[1]
        p, th = prob[name], threshold[name]
        row = {"model": name, "threshold": th, **probability_measures(yt, p, rate, th)}
        if name != CLIM:
            def stats(i, p=p, th=th):
                m = M.threshold_metrics(yt[i], p[i], th)
                return [m["tss"], m["hss"], m["recall"], m["false_alarm_rate"], m["precision"],
                        M.brier_skill(yt[i], p[i], rate)]
            lo, hi = M.region_bootstrap(regions_t, stats, args.n_boot)
            for j, key in enumerate(["tss", "hss", "recall", "false_alarm_rate", "precision", "bss_train_clim"]):
                row[key + "_ci_low"], row[key + "_ci_high"] = lo[j], hi[j]
            if name in seed_t:
                per_seed = []
                for po, pt in zip(oof_seed[name], seed_t[name]):
                    co, ct = calibrate(po, y, pt)
                    per_seed.append(M.threshold_metrics(yt, ct, M.best_tss_threshold(y, co))["tss"])
                row["tss_seed_sd"] = float(np.std(per_seed, ddof=1))
            # Hindsight diagnostics: they use the test labels and are not forecasts.
            shifted = shift_prior(p, rate, test_rate)
            hind_th = M.best_tss_threshold(yt, p)
            shift_rows.append({
                "model": name, "mean_forecast": float(p.mean()), "observed_rate": test_rate,
                "brier": M.brier(yt, p), "bss_train_clim": M.brier_skill(yt, p, rate),
                "bss_sample_clim": M.brier_skill(yt, p, test_rate),
                "mean_forecast_shifted": float(shifted.mean()), "brier_shifted": M.brier(yt, shifted),
                "bss_sample_clim_shifted": M.brier_skill(yt, shifted, test_rate),
                "tss_cv_threshold": row["tss"], "tss_hindsight_threshold": M.threshold_metrics(yt, p, hind_th)["tss"],
                "hindsight_threshold": hind_th})
        rows.append(row)
    results = pd.DataFrame(rows)
    results.to_csv(res / "test_summary.csv", index=False)
    shift = pd.DataFrame(shift_rows)
    shift.to_csv(res / "prior_shift.csv", index=False)

    reg_rows = []
    for k, v in reg_t.items():
        err = np.abs(v - ft)
        lo, hi = M.region_bootstrap(regions_t, lambda i: err[i].mean(), args.n_boot)
        reg_rows.append({"model": k, "cv_mae_log10": float(reg_cv.set_index("model").loc[k, "cv_mae_log10"]),
                         "test_mae_log10": float(err.mean()), "ci_low": lo, "ci_high": hi,
                         "test_mae_flaring_only": float(err[test["peak_flux"].to_numpy() > 1e-9].mean())})
    reg_rows.append({"model": "Best constant in hindsight (test median)",
                     "test_mae_log10": float(np.mean(np.abs(np.median(ft) - ft)))})
    regression = pd.DataFrame(reg_rows)
    regression.to_csv(res / "regression.csv", index=False)

    out = test[["id", "region", "window_start", "peak_flux", "y"]].copy()
    for name in names:
        out["p_" + name.lower().replace(" ", "_")] = prob[name]
    out.to_csv(res / "test_predictions.csv", index=False, float_format="%.5g")

    rel = pd.DataFrame(
        [(name, kind, *r) for name in names if name != CLIM
         for kind, p in (("as issued", prob[name]), ("shifted to test rate (hindsight)", shift_prior(prob[name], rate, test_rate)))
         for r in M.reliability_curve(yt, p, RELIABILITY_EDGES)],
        columns=["model", "version", "bin_low", "bin_high", "mean_forecast", "observed_frequency", "count"])
    rel.to_csv(res / "reliability.csv", index=False)

    # ------------------------------------------------------------------ cost loss decision
    value_rows = []
    for name in names:
        if name == CLIM:
            continue
        p = prob[name]
        v_prob = decision.value_curve(yt, p, COST_RATIOS)
        v_fixed = decision.value_curve(yt, p, COST_RATIOS, threshold[name])
        v_shift = decision.value_curve(yt, shift_prior(p, rate, test_rate), COST_RATIOS)
        lo, hi = M.region_bootstrap(regions_t, lambda i, p=p: decision.value_curve(yt[i], p[i], COST_RATIOS), args.n_boot)
        for j, a in enumerate(COST_RATIOS):
            value_rows.append({"model": name, "cost_ratio": a, "value_probability_rule": v_prob[j],
                               "ci_low": lo[j], "ci_high": hi[j], "value_fixed_threshold": v_fixed[j],
                               "value_probability_rule_shifted": v_shift[j]})
    value = pd.DataFrame(value_rows)
    value.to_csv(res / "decision_value.csv", index=False)

    a = EXAMPLE_COST / EXAMPLE_LOSS
    pw = prob[working]
    ref = decision.reference_expenses(yt, a)
    example = pd.DataFrame([
        ("Never protect", ref["never"]), ("Always protect", ref["always"]),
        (f"Protect when forecast probability is at least {a:.2f}", decision.mean_expense(yt, pw >= a, a)),
        (f"Protect when the warning threshold ({threshold[working]:.3f}) is passed",
         decision.mean_expense(yt, pw >= threshold[working], a)),
        ("Perfect forecast", ref["perfect"])], columns=["policy", "expense_in_units_of_loss"])
    example["pounds_per_100_forecasts"] = example["expense_in_units_of_loss"] * EXAMPLE_LOSS * 100
    example.to_csv(res / "decision_example.csv", index=False)

    # ------------------------------------------------------------------ requirements
    w = results.set_index("model").loc[working]
    wv = value[value["model"] == working]
    band = spec["decision_band"]
    in_band = wv[(wv["cost_ratio"] >= band[0]) & (wv["cost_ratio"] <= band[1])]
    measures = {"tss": w["tss"], "recall": w["recall"], "false_alarm_rate": w["false_alarm_rate"],
                "bss_train_clim": w["bss_train_clim"], "min_value_in_band": in_band["value_probability_rule"].min()}
    intervals = {k: (w[k + "_ci_low"], w[k + "_ci_high"]) for k in ("tss", "recall", "false_alarm_rate", "bss_train_clim")}
    worst = in_band.loc[in_band["value_probability_rule"].idxmin()]
    intervals["min_value_in_band"] = (worst["ci_low"], worst["ci_high"])
    verdicts = requirements.verify(spec, measures, intervals)
    verdicts.to_csv(res / "requirements_verification.csv", index=False)

    # ------------------------------------------------------------------ worst cases
    cases = test[["id", "region", "window_start", "peak_flux", "y"]].copy()
    cases["probability"] = pw
    misses = cases[cases["y"] == 1].sort_values("probability").head(3).assign(kind="Missed flare")
    alarms = cases[cases["y"] == 0].sort_values("probability", ascending=False).head(3).assign(kind="False alarm")
    worst_cases = pd.concat([misses, alarms])
    for c in ("mag_unsigned_last", "pil_length_last", "cont_off_disc_last", "aia131_p99_tmax"):
        worst_cases[c] = test.loc[worst_cases.index, c]
        worst_cases[c + "_train_percentile"] = [(train[c] < v).mean() * 100 for v in worst_cases[c]]
    worst_cases.to_csv(res / "worst_cases.csv", index=False)
    missed = cases[(cases["y"] == 1) & (cases["probability"] < threshold[working])]
    miss_note = {"missed_events": len(missed), "missed_from_regions": int(missed["region"].nunique()),
                 "missed_by_region": missed["region"].value_counts().head(5).to_dict(),
                 "events": int(yt.sum()),
                 "median_off_disc_missed": float(test.loc[missed.index, "cont_off_disc_last"].median()),
                 "median_off_disc_hit": float(test.loc[cases[(cases["y"] == 1) & (cases["probability"] >= threshold[working])].index, "cont_off_disc_last"].median())}

    # What followed the false alarms: quiet Sun, or a flare just under the M class line?
    quiet = cases[cases["y"] == 0]
    warned = quiet["probability"] >= threshold[working]
    alarm_note = {
        "false_alarms": int(warned.sum()), "correct_rejections": int((~warned).sum()),
        "false_alarms_followed_by_c_class": float((quiet.loc[warned, "peak_flux"] >= 1e-6).mean()),
        "false_alarms_followed_by_c5_or_more": float((quiet.loc[warned, "peak_flux"] >= 5e-6).mean()),
        "correct_rejections_followed_by_c_class": float((quiet.loc[~warned, "peak_flux"] >= 1e-6).mean()),
        "false_alarms_with_no_flare_label": float((quiet.loc[warned, "peak_flux"] <= 1e-9).mean())}

    # ------------------------------------------------------------------ figures and tables
    thumbs = plots.case_thumbnails(worst_cases["id"].tolist(), args.data_root, ROOT / "data" / f"case_thumbnails{suffix}.npz")
    plots.skill_figure(cv, results, rel, yt, prob, test_rate, working, fig / "01_skill.png")
    plots.value_figure(value, working, band, fig / "02_decision_value.png")
    plots.importance_figure(imp_group, imp_single, fig / "03_importance.png")
    if thumbs is not None:
        plots.cases_figure(worst_cases, thumbs, fig / "04_worst_cases.png")

    info = {"runtime_s": round(time.time() - t0), "bootstrap_resamples": args.n_boot, "working_model": working,
            "training_event_rate": rate, "test_event_rate": test_rate, "have_cnn": bool(have_cnn),
            "accuracy_of_never_warning_on_test": 1 - test_rate,
            "requirements_sha256": hashlib.sha256(req_file.read_bytes()).hexdigest(),
            "misses": miss_note, "false_alarms": alarm_note,
            "example_cost_ratio": a, "features": len(cols)}
    (res / "run_info.json").write_text(json.dumps(info, indent=1, default=float))
    write_tables(res, summary, cv, results, shift, regression, value, example, verdicts, spec, imp_group,
                 imp_single, worst_cases, info, band)
    print(results.round(3).to_string(index=False))
    print(verdicts.round(3).to_string(index=False))
    print(f"finished in {time.time() - t0:.0f} s")


def permutation_importance(fold_models, x, y, fold, cols, repeats=5, seed=0):
    """Drop in ROC AUC on held out folds when a feature, or a group, is shuffled."""
    rng = np.random.default_rng(seed)
    groups = feature_groups(cols)
    index = {c: j for j, c in enumerate(cols)}
    sets = [("feature", c, [index[c]]) for c in cols] + [("group", g, [index[c] for c in m]) for g, m in groups.items()]
    drops = {(kind, name): [] for kind, name, _ in sets}
    for k, model in enumerate(fold_models):
        held = fold == k
        xh, yh = x[held], y[held]
        base = roc_auc_score(yh, model.predict_proba(xh)[:, 1])
        for kind, name, js in sets:
            for _ in range(repeats):
                xp = xh.copy()
                xp[:, js] = xh[rng.permutation(len(xh))][:, js]   # keeps a group's columns together
                drops[(kind, name)].append(base - roc_auc_score(yh, model.predict_proba(xp)[:, 1]))
    rows = [{"kind": kind, "name": name, "auc_drop": float(np.mean(v)), "sd": float(np.std(v)),
             "n_features": len(js)} for (kind, name, js), v in zip(sets, drops.values())]
    frame = pd.DataFrame(rows).sort_values("auc_drop", ascending=False)
    single = frame[frame["kind"] == "feature"].drop(columns=["kind", "n_features"])
    return single, frame[frame["kind"] == "group"].drop(columns="kind")


def write_tables(res, summary, cv, results, shift, regression, value, example, verdicts, spec, imp_group,
                 imp_single, worst_cases, info, band):
    """Markdown copies of the tables, in the form they appear in the README."""
    def ci(row, key, digits=2):
        if key + "_ci_low" not in row or pd.isna(row[key + "_ci_low"]):
            return f"{row[key]:.{digits}f}"
        return f"{row[key]:.{digits}f} ({row[key + '_ci_low']:.{digits}f} to {row[key + '_ci_high']:.{digits}f})"

    lines = ["# Tables", "", "Written by run_all.py. Intervals are 95% from 1000 bootstrap resamples of whole active regions.", ""]
    lines += ["## Data", "", "| Set | Samples | Active regions | M class or larger | Share | Regions with one |", "|---|---|---|---|---|---|"]
    for s in summary:
        lines.append(f"| {s['set']} | {s['samples']} | {s['active_regions']} | {s['m_plus_samples']} | "
                     f"{100 * s['m_plus_share']:.1f}% | {s['regions_with_m_plus']} |")
    lines += ["", "## Cross validation on training regions", "",
              "| Model | TSS | HSS | Recall | False alarm rate | Precision | Brier skill score | Average precision |", "|---|---|---|---|---|---|---|---|"]
    for _, r in cv.iterrows():
        tss_text = f"{r['tss']:.2f}" if pd.isna(r.get("tss_ci_low")) else f"{r['tss']:.2f} ({r['tss_ci_low']:.2f} to {r['tss_ci_high']:.2f})"
        ap = "" if pd.isna(r.get("avg_precision")) else f"{r['avg_precision']:.2f}"
        prec = "n/a" if pd.isna(r["precision"]) else f"{r['precision']:.2f}"
        lines.append(f"| {r['model']} | {tss_text} | {r['hss']:.2f} | {r['recall']:.2f} | {r['false_alarm_rate']:.2f} | "
                     f"{prec} | {r['bss_train_clim']:.2f} | {ap} |")
    lines += ["", "## Official test set", "",
              "| Model | Threshold | TSS | HSS | Recall | False alarm rate | Precision | Accuracy | Brier score | BSS vs training climatology | BSS vs test rate | Average precision | TSS sd over seeds |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in results.iterrows():
        prec = "n/a" if pd.isna(r["precision"]) else ci(r, "precision")
        ap = "" if pd.isna(r.get("avg_precision")) else f"{r['avg_precision']:.2f}"
        sd = "" if pd.isna(r.get("tss_seed_sd")) else f"{r['tss_seed_sd']:.3f}"
        th = "none" if r["threshold"] >= 1 else f"{r['threshold']:.3f}"
        lines.append(f"| {r['model']} | {th} | {ci(r, 'tss')} | {ci(r, 'hss')} | {ci(r, 'recall')} | {ci(r, 'false_alarm_rate')} | "
                     f"{prec} | {r['accuracy']:.3f} | {r['brier']:.3f} | {ci(r, 'bss_train_clim')} | {r['bss_sample_clim']:.2f} | {ap} | {sd} |")
    lines += ["", "## Effect of the different event rate (hindsight columns use test labels)", "",
              "| Model | Mean forecast | Observed rate | BSS vs test rate, as issued | BSS vs test rate, shifted in hindsight | TSS, threshold from cross validation | TSS, best threshold in hindsight |",
              "|---|---|---|---|---|---|---|"]
    for _, r in shift.iterrows():
        lines.append(f"| {r['model']} | {r['mean_forecast']:.3f} | {r['observed_rate']:.3f} | {r['bss_sample_clim']:.2f} | "
                     f"{r['bss_sample_clim_shifted']:.2f} | {r['tss_cv_threshold']:.2f} | {r['tss_hindsight_threshold']:.2f} |")
    lines += ["", "## Regression of log10 peak flux (mean absolute error)", "", "| Model | Cross validation | Test | Test, flaring samples only |", "|---|---|---|---|"]
    for _, r in regression.iterrows():
        cvm = "" if pd.isna(r.get("cv_mae_log10")) else f"{r['cv_mae_log10']:.2f}"
        te = f"{r['test_mae_log10']:.2f}" if pd.isna(r.get("ci_low")) else f"{r['test_mae_log10']:.2f} ({r['ci_low']:.2f} to {r['ci_high']:.2f})"
        fl = "" if pd.isna(r.get("test_mae_flaring_only")) else f"{r['test_mae_flaring_only']:.2f}"
        lines.append(f"| {r['model']} | {cvm} | {te} | {fl} |")
    lines += ["", f"## Decision example (illustrative: cost {EXAMPLE_COST} pounds, loss {EXAMPLE_LOSS} pounds)", "",
              "| Policy | Pounds per 100 forecasts |", "|---|---|"]
    for _, r in example.iterrows():
        lines.append(f"| {r['policy']} | {r['pounds_per_100_forecasts']:,.0f} |")
    lines += ["", "## Relative economic value of the working model (probability rule)", "", "| C/L | Value | 95% interval | Value, fixed warning threshold |", "|---|---|---|---|"]
    wv = value[value["model"] == info["working_model"]]
    for target in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
        r = wv.iloc[(wv["cost_ratio"] - target).abs().argmin()]
        lines.append(f"| {r['cost_ratio']:.3f} | {r['value_probability_rule']:.2f} | {r['ci_low']:.2f} to {r['ci_high']:.2f} | {r['value_fixed_threshold']:.2f} |")
    positive = wv[wv["value_probability_rule"] > 0]["cost_ratio"]
    lines += ["", f"Value is positive for C/L from {positive.min():.3f} to {positive.max():.3f} on the grid."]
    lines += ["", "## Requirements", "", "| ID | Measure | Required | Measured on test | 95% interval | Verdict |", "|---|---|---|---|---|---|"]
    for _, r in verdicts.iterrows():
        lines.append(f"| {r['id']} | {r['measure']} | {r['comparison']} {r['threshold']} | {r['measured']:.3f} | "
                     f"{r['ci_low']:.3f} to {r['ci_high']:.3f} | {r['verdict']} |")
    lines += ["", "## Permutation importance by feature group (drop in ROC AUC, held out training folds)", "", "| Group | Features | AUC drop |", "|---|---|---|"]
    for _, r in imp_group.iterrows():
        lines.append(f"| {r['name']} | {r['n_features']} | {r['auc_drop']:.4f} |")
    lines += ["", "## Top single features", "", "| Feature | AUC drop |", "|---|---|"]
    for _, r in imp_single.head(8).iterrows():
        lines.append(f"| {readable_name(r['name'])} (`{r['name']}`) | {r['auc_drop']:.4f} |")
    lines += ["", "## Worst cases of the working model on the test set", "",
              "| Kind | Sample | Peak flux (W/m2) | Forecast probability | Unsigned field percentile | Inversion line percentile | Off disc share |", "|---|---|---|---|---|---|---|"]
    for _, r in worst_cases.iterrows():
        lines.append(f"| {r['kind']} | {r['id']} | {r['peak_flux']:.2g} | {r['probability']:.3f} | {r['mag_unsigned_last_train_percentile']:.0f} | "
                     f"{r['pil_length_last_train_percentile']:.0f} | {r['cont_off_disc_last']:.2f} |")
    (res / "tables.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
