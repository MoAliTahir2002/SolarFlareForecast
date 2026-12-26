"""Turn the SDOBenchmark image patches into a table of physical proxies.

The patches are 8 bit JPEGs, not calibrated science data. The dataset code
clips each magnetogram to +/-250 gauss and maps it linearly to 0..255, and
clips each AIA channel and maps it on a log scale. Everything computed here
is therefore a proxy for the physical quantity it is named after.
"""
import numpy as np
from scipy import ndimage

AIA_CHANNELS = ["94", "131", "171", "193", "211", "304", "335", "1700"]
CHANNELS = AIA_CHANNELS + ["continuum", "magnetogram"]

# Minutes before the forecast window opens at which the four images are taken.
SLOT_MINUTES = (720, 300, 90, 10)
SLOT_TOLERANCE = 45

MAG_CLIP_GAUSS = 250.0   # clipping used when the dataset was rendered
NOISE_GAUSS = 25.0       # below this the signal is mostly JPEG and sensor noise
STRONG_GAUSS = 100.0     # "strong field" threshold
PIL_DILATION = 2         # pixels by which each polarity is grown to find where they meet


def to_gauss(pixels):
    """Map 0..255 magnetogram pixels back to an approximate field in gauss."""
    return (np.asarray(pixels, dtype=np.float32) - 127.5) / 127.5 * MAG_CLIP_GAUSS


def inversion_line_mask(b):
    """Pixels where strong positive and strong negative field lie close together.

    Each polarity mask is grown by a few pixels; the overlap marks the strong
    gradient part of the polarity inversion line.
    """
    pos = ndimage.binary_dilation(b > STRONG_GAUSS, iterations=PIL_DILATION)
    neg = ndimage.binary_dilation(b < -STRONG_GAUSS, iterations=PIL_DILATION)
    return pos & neg


def magnetogram_features(pixels):
    b = to_gauss(pixels)
    absb = np.abs(b)
    signal = absb > NOISE_GAUSS
    unsigned = float(absb[signal].sum())
    net = float(b[signal].sum())
    gy, gx = np.gradient(b)
    grad = np.hypot(gx, gy)
    pil = inversion_line_mask(b)
    n = b.size
    return {
        "mag_unsigned": unsigned / n,                      # mean unsigned field, gauss
        "mag_imbalance": abs(net) / unsigned if unsigned > 0 else 0.0,
        "mag_strong_area": float((absb > STRONG_GAUSS).mean()),
        "mag_saturated_area": float((absb > 0.96 * MAG_CLIP_GAUSS).mean()),
        "mag_std": float(b.std()),
        "mag_grad_mean": float(grad.mean()),               # gauss per pixel
        "pil_length": float(pil.sum()),                    # pixels
        "pil_flux": float(absb[pil].sum()) / n,            # unsigned field near the line
    }


def continuum_features(pixels):
    p = np.asarray(pixels, dtype=np.float32)
    on_disc = p > 8
    if on_disc.sum() < 100:
        return {"cont_dark_area": np.nan, "cont_umbra_area": np.nan, "cont_off_disc": 1.0}
    med = np.median(p[on_disc])
    return {
        "cont_dark_area": float((p[on_disc] < 0.85 * med).mean()),   # spots, also limb darkening
        "cont_umbra_area": float((p[on_disc] < 0.60 * med).mean()),
        "cont_off_disc": float(1.0 - on_disc.mean()),                # how close to the limb
    }


def aia_features(pixels, channel):
    p = np.asarray(pixels, dtype=np.float32)
    return {
        f"aia{channel}_mean": float(p.mean()),
        f"aia{channel}_p99": float(np.percentile(p, 99)),
    }


def image_features(pixels, channel):
    if channel == "magnetogram":
        return magnetogram_features(pixels)
    if channel == "continuum":
        return continuum_features(pixels)
    return aia_features(pixels, channel)


def assign_slot(minutes_before):
    """Index of the nominal time step an image belongs to, or None."""
    gaps = [abs(minutes_before - s) for s in SLOT_MINUTES]
    k = int(np.argmin(gaps))
    return k if gaps[k] <= SLOT_TOLERANCE else None


def summarise_steps(steps):
    """Combine per time step features into one row.

    steps is a list of four dicts (oldest first); a missing image leaves its
    keys out. For every feature the row holds the latest available value
    (_last) and the change from the earliest to the latest value (_delta).
    AIA 99th percentiles also get the maximum over the window (_tmax), which
    picks up brightenings during the 12 hours.
    """
    names = sorted({k for s in steps for k in s})
    row = {}
    for name in names:
        values = [s[name] for s in steps if name in s and not np.isnan(s[name])]
        row[name + "_last"] = values[-1] if values else np.nan
        row[name + "_delta"] = values[-1] - values[0] if len(values) > 1 else np.nan
        if name.endswith("_p99"):
            row[name + "_tmax"] = max(values) if values else np.nan
    return row


def feature_groups(columns):
    """Group feature columns by what they measure, for grouped importance."""
    groups = {
        "Magnetogram: field strength and area": [],
        "Magnetogram: polarity inversion line": [],
        "Magnetogram: change over 12 h": [],
        "Continuum: sunspot darkness": [],
        "EUV hot channels (94, 131)": [],
        "EUV other channels": [],
        "UV 1700": [],
        "EUV and UV: change over 12 h": [],
        "Limb distance and data quality": [],
    }
    for c in columns:
        delta = c.endswith("_delta")
        if c in ("n_steps", "n_flagged") or c.startswith("cont_off_disc"):
            groups["Limb distance and data quality"].append(c)
        elif c.startswith(("mag_", "pil_")):
            if delta:
                groups["Magnetogram: change over 12 h"].append(c)
            elif c.startswith("pil_"):
                groups["Magnetogram: polarity inversion line"].append(c)
            else:
                groups["Magnetogram: field strength and area"].append(c)
        elif c.startswith("cont_"):
            groups["Continuum: sunspot darkness"].append(c)
        elif delta:
            groups["EUV and UV: change over 12 h"].append(c)
        elif c.startswith(("aia94_", "aia131_")):
            groups["EUV hot channels (94, 131)"].append(c)
        elif c.startswith("aia1700_"):
            groups["UV 1700"].append(c)
        else:
            groups["EUV other channels"].append(c)
    return {k: v for k, v in groups.items() if v}


BASE_LABELS = {
    "mag_unsigned": "Unsigned field", "mag_imbalance": "Polarity imbalance", "mag_strong_area": "Strong field area",
    "mag_saturated_area": "Saturated field area", "mag_std": "Field spread", "mag_grad_mean": "Field gradient",
    "pil_length": "Inversion line length", "pil_flux": "Field near inversion line",
    "cont_dark_area": "Sunspot area", "cont_umbra_area": "Umbra area", "cont_off_disc": "Off disc share",
    "n_steps": "Time steps available", "n_flagged": "Flagged images",
}
SUFFIX_LABELS = {"last": "latest", "delta": "change over 12 h", "tmax": "maximum over 12 h"}


def readable_name(column):
    """Plain label for a feature column, for figures and tables."""
    if column in BASE_LABELS:
        return BASE_LABELS[column]
    base, suffix = column.rsplit("_", 1)
    if base.startswith("aia"):
        channel, stat = base[3:].split("_")
        label = f"AIA {channel} " + ("brightest 1%" if stat == "p99" else "mean brightness")
    else:
        label = BASE_LABELS[base]
    return f"{label}, {SUFFIX_LABELS[suffix]}"
