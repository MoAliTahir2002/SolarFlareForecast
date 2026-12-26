"""Cost loss model of a protect or do not protect decision.

Protecting (for example putting an instrument in safe mode) costs C whether
or not a flare follows. Not protecting costs L if a flare does follow. All
expenses here are divided by L, so the only parameter is the ratio C/L.
"""
import numpy as np


def mean_expense(y, act, cost_ratio):
    """Average expense per forecast, in units of the loss L."""
    y = np.asarray(y, dtype=float)
    act = np.asarray(act, dtype=float)
    return float(np.mean(act * cost_ratio + (1.0 - act) * y))


def reference_expenses(y, cost_ratio):
    """Expense of always protecting, never protecting and a perfect forecast."""
    rate = float(np.mean(y))
    return {"always": cost_ratio, "never": rate, "perfect": cost_ratio * rate}


def relative_value(y, act, cost_ratio):
    """Relative economic value of acting on a forecast.

    1 means as good as a perfect forecast, 0 means no better than the cheaper
    of always and never protecting, negative means worse than that.
    """
    ref = reference_expenses(y, cost_ratio)
    blind = min(ref["always"], ref["never"])
    gap = blind - ref["perfect"]
    if gap <= 0:
        return float("nan")
    return (blind - mean_expense(y, act, cost_ratio)) / gap


def value_curve(y, p, cost_ratios, threshold=None):
    """Relative value at each cost ratio.

    With threshold=None the rule is "protect when the forecast probability is
    at least C/L", which is the cheapest rule if the probabilities are well
    calibrated. With a number, the same fixed threshold is used throughout.
    """
    p = np.asarray(p, dtype=float)
    return np.array([
        relative_value(y, p >= (a if threshold is None else threshold), a) for a in cost_ratios
    ])
