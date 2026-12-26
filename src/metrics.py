"""Forecast verification measures for a rare yes/no event.

Notation for the 2 x 2 table: tp hits, fn misses, fp false alarms,
tn correct rejections.
"""
import numpy as np


def contingency(y, warn):
    y = np.asarray(y, dtype=bool)
    warn = np.asarray(warn, dtype=bool)
    tp = int(np.sum(y & warn))
    fn = int(np.sum(y & ~warn))
    fp = int(np.sum(~y & warn))
    tn = int(np.sum(~y & ~warn))
    return tp, fn, fp, tn


def _ratio(a, b):
    return a / b if b > 0 else float("nan")


def recall(tp, fn, fp, tn):
    """Share of events that were warned of (probability of detection)."""
    return _ratio(tp, tp + fn)


def false_alarm_rate(tp, fn, fp, tn):
    """Share of quiet cases that received a warning (probability of false detection)."""
    return _ratio(fp, fp + tn)


def precision(tp, fn, fp, tn):
    """Share of warnings that were followed by an event."""
    return _ratio(tp, tp + fp)


def tss(tp, fn, fp, tn):
    """True skill statistic: recall minus false alarm rate. 0 for no skill, 1 for perfect."""
    return recall(tp, fn, fp, tn) - false_alarm_rate(tp, fn, fp, tn)


def hss(tp, fn, fp, tn):
    """Heidke skill score: share correct, relative to what chance agreement would give."""
    denom = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    return _ratio(2.0 * (tp * tn - fp * fn), denom)


def accuracy(tp, fn, fp, tn):
    return _ratio(tp + tn, tp + fn + fp + tn)


def brier(y, p):
    y = np.asarray(y, dtype=float)
    return float(np.mean((np.asarray(p, dtype=float) - y) ** 2))


def brier_skill(y, p, p_ref):
    """1 minus Brier score over the Brier score of a reference forecast."""
    ref = brier(y, np.broadcast_to(p_ref, np.shape(y)))
    return 1.0 - brier(y, p) / ref if ref > 0 else float("nan")


def threshold_metrics(y, p, threshold):
    c = contingency(y, np.asarray(p) >= threshold)
    return {
        "tss": tss(*c), "hss": hss(*c), "precision": precision(*c), "recall": recall(*c),
        "false_alarm_rate": false_alarm_rate(*c), "accuracy": accuracy(*c),
    }


def best_tss_threshold(y, p):
    """Probability threshold with the highest TSS. Ties go to the lowest threshold."""
    y = np.asarray(y, dtype=bool)
    p = np.asarray(p, dtype=float)
    candidates = np.unique(p)
    order = np.argsort(p)
    ys = y[order]
    ps = p[order]
    # Events and quiet cases strictly below each candidate threshold.
    below = np.searchsorted(ps, candidates, side="left")
    events_below = np.concatenate([[0], np.cumsum(ys)])[below]
    quiet_below = below - events_below
    n_event, n_quiet = y.sum(), (~y).sum()
    score = (n_event - events_below) / n_event - (n_quiet - quiet_below) / n_quiet
    return float(candidates[int(np.argmax(score))])


def reliability_curve(y, p, edges):
    """Mean forecast, observed frequency and count for each probability bin."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    which = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        m = which == b
        if m.any():
            rows.append((edges[b], edges[b + 1], float(p[m].mean()), float(y[m].mean()), int(m.sum())))
    return rows


def region_bootstrap(regions, statistic, n_boot=1000, seed=0):
    """Percentile interval for statistic(index) when whole regions are resampled.

    Samples from one active region are correlated, so the region is the unit
    that is drawn with replacement. statistic receives an index array into
    the original samples and returns a float or an array of floats.
    """
    regions = np.asarray(regions)
    unique, inverse = np.unique(regions, return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(len(unique))]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(unique), len(unique))
        draws.append(statistic(np.concatenate([members[k] for k in pick])))
    draws = np.asarray(draws, dtype=float)
    return np.nanpercentile(draws, 2.5, axis=0), np.nanpercentile(draws, 97.5, axis=0)
