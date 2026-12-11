"""
Predict residue cover for ONE real field photo with the trained model.

Example:
    python src/analyze_real_image.py data/real/images/IMG_0401.JPG
"""
import argparse

import cv2
import joblib
import numpy as np

from real_features import REAL_FEATURE_NAMES, extract_real_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default="results/real/model.joblib")
    args = ap.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Could not read {args.image}")
    f = extract_real_features(img)
    model = joblib.load(args.model)
    pct = float(np.clip(model.predict([[f[k] for k in REAL_FEATURE_NAMES]])[0], 0, 100))
    cls = "low" if pct <= 15 else "medium" if pct <= 30 else "high"

    print(f"Image:                {args.image}")
    print(f"Green plants (ExG):   {f['green_cover']:.1f} %")
    print(f"Residue cover:        {pct:.1f} %  -> {cls.upper()}")
    if pct > 30:
        print("                      (> 30 % = counts as conservation tillage)")


if __name__ == "__main__":
    main()
