"""Load the written requirements and check measured values against them."""
import json
from pathlib import Path

import pandas as pd

REQUIREMENTS_FILE = Path(__file__).resolve().parents[1] / "requirements" / "requirements.json"


def load(path=REQUIREMENTS_FILE):
    return json.loads(Path(path).read_text())


def meets(measured, comparison, threshold):
    if comparison == "at least":
        return measured >= threshold
    if comparison == "at most":
        return measured <= threshold
    if comparison == "above":
        return measured > threshold
    raise ValueError(f"unknown comparison: {comparison}")


def verify(spec, measures, intervals=None):
    """One row per requirement: threshold, measured value, interval and verdict.

    measures maps a measure name to its value on the test set. intervals maps
    the same names to a (low, high) bootstrap interval where one exists. The
    verdict uses the measured value; the interval is reported beside it.
    """
    rows = []
    for r in spec["requirements"]:
        value = measures[r["measure"]]
        low, high = (intervals or {}).get(r["measure"], (None, None))
        rows.append({
            "id": r["id"], "measure": r["measure"], "comparison": r["comparison"],
            "threshold": r["threshold"], "measured": value, "ci_low": low, "ci_high": high,
            "verdict": "Pass" if meets(value, r["comparison"], r["threshold"]) else "Fail",
        })
    return pd.DataFrame(rows)
