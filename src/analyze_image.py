"""
Analyze ONE image: print the tillage metrics, predict the quality class
(if a trained model exists) and save an overlay picture.

Example:
    python src/analyze_image.py data/synthetic/poor/poor_000.png
"""
import argparse
from pathlib import Path

import cv2
import joblib
import numpy as np

from features import FEATURE_NAMES, draw_overlay, extract_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default="results/model.joblib")
    ap.add_argument("--out", default="results/overlay.png")
    args = ap.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Could not read {args.image}")

    feats = extract_features(img)
    print(f"Image: {args.image}")
    for k in FEATURE_NAMES:
        print(f"  {k:18s} {feats[k]:10.2f}")

    label = ""
    if Path(args.model).exists():
        model = joblib.load(args.model)
        x = np.array([[feats[k] for k in FEATURE_NAMES]])
        label = model.predict(x)[0]
        proba = model.predict_proba(x)[0]
        print(f"\nPredicted quality: {label.upper()}")
        for cls, p in zip(model.classes_, proba):
            print(f"  {cls:7s} {p:.2f}")

    # save original | overlay side by side
    overlay = draw_overlay(img)
    panel = np.hstack([img, overlay])
    text = f"residue {feats['residue_cover']:.1f}%  clods {feats['clod_count']}"
    if label:
        text += f"  -> {label}"
    cv2.putText(panel, text, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 255, 255), 1, cv2.LINE_AA)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, panel)
    print(f"\nOverlay saved to {args.out}  (green = residue, red = clods)")


if __name__ == "__main__":
    main()
