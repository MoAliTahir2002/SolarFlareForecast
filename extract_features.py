"""Step 1 (needs the 3.6 GB image download): images to features.

    python extract_features.py --data-root /path/to/SDOBenchmark-data-full

Writes data/features.csv.gz (committed, a few MB) and data/cache/cnn_inputs.npz
(not committed, input to train_cnn.py). Images flagged as noisy in their EXIF
description are treated as missing. No label is used apart from being copied
into the table.
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.features import CHANNELS, assign_slot, image_features, summarise_steps

ROOT = Path(__file__).resolve().parent
CNN_CHANNELS = ["magnetogram", "continuum", "131", "171"]
CNN_SIZE = 64


def read_image(path):
    """Return (pixels, flagged). Pixels is a 256 x 256 uint8 array."""
    with Image.open(path) as im:
        flagged = "flagged" in str(im.getexif().get(270, ""))
        pixels = np.asarray(im.convert("L"))
    return pixels, flagged


def shrink(pixels, size=CNN_SIZE):
    """Block average a square image down to size x size."""
    k = pixels.shape[0] // size
    return pixels[:size * k, :size * k].reshape(size, k, size, k).mean(axis=(1, 3))


def process_sample(folder, window_start):
    steps = [dict() for _ in range(4)]
    thumbs = {}
    n_flagged = 0
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".jpg") or "__" not in name:
            continue
        stamp, channel = name[:-4].split("__")
        if channel not in CHANNELS:
            continue
        taken = pd.to_datetime(stamp, format="%Y-%m-%dT%H%M%S")
        slot = assign_slot((window_start - taken).total_seconds() / 60.0)
        if slot is None:
            continue
        pixels, flagged = read_image(os.path.join(folder, name))
        if flagged or pixels.shape != (256, 256):
            n_flagged += int(flagged)
            continue
        steps[slot].update(image_features(pixels, channel))
        if channel in CNN_CHANNELS:
            thumbs[(slot, channel)] = shrink(pixels)
    row = summarise_steps(steps)
    row["n_steps"] = sum(1 for s in steps if "mag_unsigned" in s)
    row["n_flagged"] = n_flagged

    # CNN input: each chosen channel at its latest available time step.
    stack = np.zeros((len(CNN_CHANNELS), CNN_SIZE, CNN_SIZE), dtype=np.uint8)
    for c, channel in enumerate(CNN_CHANNELS):
        fill = 128 if channel == "magnetogram" else 0
        stack[c] = fill
        for slot in (3, 2, 1, 0):
            if (slot, channel) in thumbs:
                stack[c] = np.round(thumbs[(slot, channel)]).astype(np.uint8)
                break
    return row, stack


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--limit", type=int, default=None, help="only the first N samples per set (for a quick check)")
    args = parser.parse_args()
    root = Path(args.data_root)

    rows, stacks = [], []
    t0 = time.time()
    for split in ("training", "test"):
        meta = pd.read_csv(root / split / "meta_data.csv", parse_dates=["start", "end"])
        if args.limit:
            meta = meta.head(args.limit)
        for i, m in enumerate(meta.itertuples()):
            region, rest = m.id.split("_", 1)
            row, stack = process_sample(root / split / region / rest, m.end)
            row.update(id=m.id, split=split, region=int(region), window_start=m.end, peak_flux=m.peak_flux)
            rows.append(row)
            stacks.append(stack)
            if (i + 1) % 1000 == 0:
                print(f"{split}: {i + 1}/{len(meta)} samples, {time.time() - t0:.0f} s", flush=True)

    table = pd.DataFrame(rows)
    first = ["id", "split", "region", "window_start", "peak_flux", "n_steps", "n_flagged"]
    table = table[first + sorted(c for c in table.columns if c not in first)]
    out = ROOT / "data" / ("features.csv.gz" if not args.limit else "features_check.csv.gz")
    table.to_csv(out, index=False, float_format="%.5g")
    if not args.limit:
        cache = ROOT / "data" / "cache"
        cache.mkdir(exist_ok=True)
        np.savez_compressed(cache / "cnn_inputs.npz", x=np.stack(stacks), id=table["id"].to_numpy().astype(str),
                            channels=np.array(CNN_CHANNELS))
    print(f"wrote {out} with {len(table)} rows and {table.shape[1] - 5} feature columns in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
