"""
Prepare the real USGS dataset.

Source (free, CC0 license):
    USGS data release "Crop Residue Cover In-Field Photographs, WorldView-3
    Spectral Indices, and Derived Residue Maps for Maryland, USA, 2015-2022"
    https://doi.org/10.5066/P13DX6FS

The CSV gives for every photo the measured ground cover fractions:
    fR    = crop residue
    fGV   = green vegetation
    fSoil = bare soil

This script
    1. matches CSV rows with photo files
    2. removes duplicate photos (same file under two names)
    3. puts each photo into a residue class
           low    : residue < 15 %   (clean, intensive tillage)
           medium : 15 - 30 %
           high   : > 30 %           (conservation tillage, the usual 30 % rule)
    4. uses ALL photos (or, with --per-class N, N photos per class)
    5. saves smaller copies (1000 px) to data/real/images + data/real/labels.csv

Example:
    python src/prepare_real_data.py --csv path/to/fractional_crop_residue_...csv
                                    --photos path/to/GroundCoverPhotographs
"""
import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

BINS = [-0.01, 0.15, 0.30, 1.01]
CLASSES = ["low", "medium", "high"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--photos", required=True)
    ap.add_argument("--out", default="data/real")
    ap.add_argument("--per-class", type=int, default=0,
                    help="photos per class; 0 = use ALL photos (default)")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    photos = Path(args.photos)
    df = df[df["photo_id"].apply(lambda p: (photos / p).exists())]
    df = df.drop_duplicates("photo_id").copy()
    # some photos exist twice under different names (e.g. IMG_2284B / IMG_2284D)
    # -> same file content = same hash -> keep only one, else train/test leak
    df["md5"] = df["photo_id"].apply(
        lambda p: hashlib.md5((photos / p).read_bytes()).hexdigest())
    n_before = len(df)
    df = df.drop_duplicates("md5")
    print(f"Removed {n_before - len(df)} duplicate photos")
    df["cls"] = pd.cut(df["fR"], BINS, labels=CLASSES).astype(str)
    print(f"{len(df)} photos with labels. Class counts:\n{df['cls'].value_counts()}")

    if args.per_class > 0:   # balanced subset: same number per class
        sel = pd.concat([g.sample(min(args.per_class, len(g)), random_state=args.seed)
                         for _, g in df.groupby("cls")])
    else:                    # use all photos
        sel = df

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    for i, pid in enumerate(sel["photo_id"], 1):
        if i % 100 == 0:
            print(f"  resized {i}/{len(sel)} photos")
        img = cv2.imread(str(photos / pid))
        scale = 1000 / max(img.shape[:2])
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / "images" / pid), img, [cv2.IMWRITE_JPEG_QUALITY, 92])

    cols = ["photo_id", "fR", "fGV", "fSoil", "year", "residue_type",
            "cover_crop_residue", "cls"]
    sel[cols].rename(columns={"year": "date"}).to_csv(out / "labels.csv", index=False)
    print(f"Saved {len(sel)} images to {out / 'images'} and labels to {out / 'labels.csv'}")


if __name__ == "__main__":
    main()
