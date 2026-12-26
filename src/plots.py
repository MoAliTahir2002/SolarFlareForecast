"""Figures for the README. Each one is drawn from saved results."""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from src.features import readable_name

COLOURS = {"Magnetic logistic": "#257de0", "Gradient boosting": "#f47230", "Small CNN": "#00b894",
           "Climatology": "#666666"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 150, "savefig.bbox": "tight",
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def skill_figure(cv, results, rel, y, prob, test_rate, working, path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), gridspec_kw={"width_ratios": [1.15, 1, 1]})

    ax = axes[0]
    models = [m for m in results["model"] if m != "Climatology"]
    for j, name in enumerate(models):
        for frame, dx, marker, label in ((cv, -0.12, "o", "Cross validation (training regions)"),
                                         (results, 0.12, "s", "Official test set")):
            r = frame.set_index("model").loc[name]
            face = "white" if marker == "o" else COLOURS[name]
            ax.errorbar(j + dx, r["tss"], yerr=[[r["tss"] - r["tss_ci_low"]], [r["tss_ci_high"] - r["tss"]]],
                        fmt=marker, color=COLOURS[name], mfc=face, ms=8, capsize=3, lw=1.5)
            ax.annotate(f"{r['tss']:.2f}", (j + dx, r["tss_ci_high"]), xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(models)), [m.replace(" ", "\n") for m in models])
    ax.set_xlim(-0.5, len(models) - 0.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("True skill statistic")
    ax.set_title("Skill at the fixed warning threshold")
    handles = [Line2D([], [], marker="o", color=MUTED, mfc="white", ms=8, lw=0, label="Cross validation (training regions)"),
               Line2D([], [], marker="s", color=MUTED, ms=8, lw=0, label="Official test set")]
    ax.legend(handles=handles, loc="lower left", fontsize=9)
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
    ax.text(0.80, 0.86, "perfect", color=MUTED, fontsize=9, rotation=40, ha="center", va="center")
    r = rel[rel["model"] == working]
    for version, style, face, label in (("as issued", "-", COLOURS[working], "As issued (calibrated on training)"),
                                        ("shifted to test rate (hindsight)", "--", "white", "Shifted to the test rate (hindsight)")):
        part = r[r["version"] == version]
        ax.plot(part["mean_forecast"], part["observed_frequency"], style, marker="o", ms=7, lw=2,
                color=COLOURS[working], mfc=face, label=label)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Forecast probability (bin mean)")
    ax.set_ylabel("Observed frequency of M class or larger")
    ax.set_title(f"Reliability on the test set: {working.lower()}")
    ax.legend(loc="lower right", fontsize=9)

    ax = axes[2]
    for name in models:
        precision, recall, _ = precision_recall_curve(y, prob[name])
        ax.plot(recall, precision, color=COLOURS[name], lw=2, label=name)
    ax.axhline(test_rate, color=MUTED, lw=1, ls=":")
    ax.text(0.99, test_rate + 0.015, f"no skill (test event rate {test_rate:.2f})", color=MUTED, fontsize=9, ha="right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision against recall on the test set")
    ax.legend(loc="upper right", fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def value_figure(value, working, band, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axvspan(band[0], band[1], color="#efefef", lw=0)
    ax.text(np.sqrt(band[0] * band[1]), 0.97, "band named in requirement R5", ha="center", va="top", fontsize=9, color=MUTED)
    ax.axhline(0, color=MUTED, lw=1)
    for name in value["model"].unique():
        part = value[value["model"] == name]
        ax.plot(part["cost_ratio"], part["value_probability_rule"], color=COLOURS[name], lw=2.2 if name == working else 1.5,
                label=f"{name}: protect when probability is at least C/L")
        if name == working:
            ax.fill_between(part["cost_ratio"], part["ci_low"], part["ci_high"], color=COLOURS[name], alpha=0.15, lw=0)
            ax.plot(part["cost_ratio"], part["value_fixed_threshold"], color=COLOURS[name], lw=1.5, ls="--",
                    label=f"{name}: protect at the fixed warning threshold")
    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 0.9], ["0.01", "0.02", "0.05", "0.1", "0.2", "0.5", "0.9"])
    ax.set_ylim(-0.5, 1)
    ax.set_xlabel("Cost of protecting divided by loss if unprotected (C/L)")
    ax.set_ylabel("Relative economic value")
    ax.set_title("Value of acting on the forecast, test set (0 = best of always or never protecting)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8.5)
    fig.savefig(path)
    plt.close(fig)


def importance_figure(groups, single, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, frame, title in ((axes[0], groups, "Feature groups shuffled together"),
                             (axes[1], single.head(10), "Ten most important single features")):
        frame = frame.iloc[::-1]
        names = frame["name"] if "n_features" in frame else frame["name"].map(readable_name)
        ax.barh(names, frame["auc_drop"], xerr=frame["sd"], color="#257de0", height=0.6,
                error_kw={"ecolor": MUTED, "lw": 1})
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_xlabel("Drop in ROC AUC on held out training folds")
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def case_thumbnails(ids, data_root, cache_file):
    """Magnetogram and AIA 131 patch (latest time step) for the listed samples.

    Read from the image download when data_root is given, and stored in a
    small file so the figure can be redrawn without the download.
    """
    if data_root is not None:
        from PIL import Image
        thumbs = {}
        for sample in ids:
            region, rest = sample.split("_", 1)
            folder = next(p for p in (Path(data_root) / s / region / rest for s in ("test", "training")) if p.is_dir())
            for channel in ("magnetogram", "131"):
                files = sorted(f for f in os.listdir(folder) if f.endswith(f"__{channel}.jpg"))
                with Image.open(folder / files[-1]) as im:
                    thumbs[f"{sample}|{channel}"] = np.asarray(im.convert("L").resize((128, 128)))
        np.savez_compressed(cache_file, **thumbs)
    if not Path(cache_file).exists():
        print("no case thumbnails stored; run once with --data-root to draw figure 4")
        return None
    stored = np.load(cache_file)
    if any(f"{s}|magnetogram" not in stored for s in ids):
        print("stored case thumbnails are for other samples; run with --data-root to refresh figure 4")
        return None
    return stored


def cases_figure(cases, thumbs, path):
    n = len(cases)
    fig, axes = plt.subplots(2, n, figsize=(2.3 * n, 5.4))
    for j, (_, r) in enumerate(cases.iterrows()):
        for i, (channel, cmap) in enumerate((("magnetogram", "gray"), ("131", "magma"))):
            ax = axes[i, j]
            ax.imshow(thumbs[f"{r['id']}|{channel}"], cmap=cmap, vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
        axes[0, j].set_title(f"{r['kind']}\nregion {r['region']}, {pd.to_datetime(r['window_start']):%d %b %Y}\n"
                             f"peak flux {r['peak_flux']:.1e} W/m2\nforecast probability {r['probability']:.2f}",
                             fontsize=8.5, loc="center", fontweight="normal")
    axes[0, 0].set_ylabel("HMI magnetogram", fontsize=9)
    axes[1, 0].set_ylabel("AIA 131", fontsize=9)
    fig.suptitle("Largest errors of the working model on the test set (last image before the forecast window)",
                 fontsize=11, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
