"""
Train a classifier that predicts tillage quality (good / medium / poor)
from the hand-made image features.

Steps
  1. Read every image in data/<dataset>/<class>/
  2. Extract features  -> results/features.csv
  3. Split 75% train / 25% test (stratified = same class balance in both)
  4. Train a Random Forest, check it with 5-fold cross-validation
  5. Save: accuracy report, confusion matrix, feature importance, model

Example:
    python src/train_classifier.py --data data/synthetic
"""
import argparse
from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix)
from sklearn.model_selection import cross_val_score, train_test_split

from features import FEATURE_NAMES, extract_features

CLASSES = ["good", "medium", "poor"]


def build_table(data_dir: Path) -> pd.DataFrame:
    rows = []
    for cls in CLASSES:
        for path in sorted((data_dir / cls).glob("*.*")):
            img = cv2.imread(str(path))
            if img is None:
                continue
            feats = extract_features(img)
            feats.update(label=cls, file=path.name)
            rows.append(feats)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    df = build_table(Path(args.data))
    df.to_csv(out / "features.csv", index=False)
    print(f"Extracted features from {len(df)} images")
    print("\nMean feature value per class:")
    print(df.groupby("label")[FEATURE_NAMES].mean().round(2).T)

    X, y = df[FEATURE_NAMES].values, df["label"].values
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=args.seed)

    model = RandomForestClassifier(n_estimators=200, random_state=args.seed)
    cv = cross_val_score(model, X_tr, y_tr, cv=5)
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)

    acc = accuracy_score(y_te, y_pred)
    report = classification_report(y_te, y_pred, labels=CLASSES)
    text = (f"5-fold CV accuracy (train set): {cv.mean():.3f} +/- {cv.std():.3f}\n"
            f"Test accuracy: {acc:.3f}\n\n{report}")
    print("\n" + text)
    (out / "report.txt").write_text(text)

    # confusion matrix
    cm = confusion_matrix(y_te, y_pred, labels=CLASSES)
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(cmap="Blues")
    plt.title(f"Confusion matrix (test accuracy {acc:.2f})")
    plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close()

    # feature importance
    imp = pd.Series(model.feature_importances_, index=FEATURE_NAMES).sort_values()
    imp.plot.barh(color="#4a7c59")
    plt.title("Which features matter most?")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(out / "feature_importance.png", dpi=150)
    plt.close()

    joblib.dump(model, out / "model.joblib")
    print(f"Saved model and plots to {out}/")


if __name__ == "__main__":
    main()
