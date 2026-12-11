"""
Train and evaluate on REAL field photos.

Model: Random Forest REGRESSION -> predicts residue cover in % (0-100).
The class (low / medium / high) is then taken from the predicted %.

Main test: 80 / 20 split
    80 % of the photos are used for training, 20 % are kept for testing.
    The split is "stratified": low / medium / high appear in the same
    proportion in both parts. The model never sees the test photos.

Extra check: leave-date-out
    In a random split, photos from the same field (same day) can be in
    train AND test. Neighbouring photos look very similar, so the score can
    be too optimistic. Here all photos of one survey date are held out
    together -> like using the model on a NEW field. This is the stricter test.

Outputs in results/real/:
    report.txt, features.csv, test_predictions.csv
    measured_vs_predicted.png, confusion_matrix.png,
    feature_importance.png, green_cover_check.png, examples.png
    model.joblib (trained on the 80 % training part)

Example:
    python src/train_real.py --data data/real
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
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix,
                             mean_absolute_error, r2_score)
from sklearn.model_selection import GroupKFold, cross_val_predict, train_test_split

from real_features import REAL_FEATURE_NAMES, extract_real_features, green_mask, prepare

CLASSES = ["low", "medium", "high"]


def to_class(pct):
    # same limits as in prepare_real_data.py: low <= 15 % < medium <= 30 % < high
    pct = np.round(np.asarray(pct, dtype=float), 6)
    return np.where(pct <= 15, "low", np.where(pct <= 30, "medium", "high"))


def make_model(seed):
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                 random_state=seed, n_jobs=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/real")
    ap.add_argument("--out", default="results/real")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- features
    labels = pd.read_csv(data / "labels.csv")
    rows = []
    for i, (_, r) in enumerate(labels.iterrows(), 1):
        f = extract_real_features(cv2.imread(str(data / "images" / r.photo_id)))
        f.update(r.to_dict())
        rows.append(f)
        if i % 100 == 0:
            print(f"  features {i}/{len(labels)}")
    df = pd.DataFrame(rows)
    df.to_csv(out / "features.csv", index=False)

    X = df[REAL_FEATURE_NAMES].values
    y = df["fR"].values * 100              # measured residue in %
    y_cls = to_class(y)

    # ---------------------------------------------------------------- 80 / 20
    idx_train, idx_test = train_test_split(
        np.arange(len(df)), test_size=args.test_size, stratify=y_cls,
        random_state=args.seed)
    model = make_model(args.seed).fit(X[idx_train], y[idx_train])
    pred = np.clip(model.predict(X[idx_test]), 0, 100)
    y_test = y[idx_test]

    mae, r2 = mean_absolute_error(y_test, pred), r2_score(y_test, pred)
    acc = accuracy_score(to_class(y_test), to_class(pred))
    base = mean_absolute_error(y_test, np.full_like(y_test, y[idx_train].mean()))

    # ---------------------------------------------------------- leave-date-out
    n_dates = df["date"].nunique()
    pred_ldo = np.clip(cross_val_predict(make_model(args.seed), X, y,
                                         cv=GroupKFold(n_splits=n_dates),
                                         groups=df["date"].values), 0, 100)
    mae_l, r2_l = mean_absolute_error(y, pred_ldo), r2_score(y, pred_ldo)
    acc_l = accuracy_score(y_cls, to_class(pred_ldo))

    gv_r = np.corrcoef(df["green_cover"], df["fGV"])[0, 1]
    counts = pd.Series(y_cls).value_counts().reindex(CLASSES).to_dict()

    report = "\n".join([
        f"Photos: {len(df)}  (low {counts['low']}, medium {counts['medium']}, high {counts['high']})",
        f"Survey dates: {n_dates}",
        "",
        f"MAIN TEST: 80/20 split  ->  {len(idx_train)} training photos, {len(idx_test)} test photos",
        f"  MAE            {mae:5.1f} %-points",
        f"  R2             {r2:5.2f}",
        f"  Class accuracy {acc:5.2f}",
        f"  Baseline MAE   {base:5.1f} %-points  (always guess the training mean)",
        "",
        "Per-class results on the test photos:",
        classification_report(to_class(y_test), to_class(pred), labels=CLASSES, zero_division=0),
        f"EXTRA CHECK: leave-date-out ({n_dates} folds, one survey date held out each time)",
        f"  MAE            {mae_l:5.1f} %-points",
        f"  R2             {r2_l:5.2f}",
        f"  Class accuracy {acc_l:5.2f}",
        "",
        f"Green cover (ExG) vs measured fGV: r = {gv_r:.2f}",
    ])
    print("\n" + report)
    (out / "report.txt").write_text(report + "\n")

    test_df = df.iloc[idx_test][["photo_id", "date", "fR", "cls"]].copy()
    test_df["pred_residue"] = pred
    test_df["pred_class"] = to_class(pred)
    test_df.to_csv(out / "test_predictions.csv", index=False)

    # ------------------------------------------------------------------ plots
    plt.figure(figsize=(5.5, 5))
    plt.scatter(y_test, pred, s=18, alpha=0.7, color="#4a7c59")
    plt.plot([0, 100], [0, 100], "k--", lw=1, label="perfect")
    for t in (15, 30):
        plt.axvline(t, color="grey", lw=0.6, ls=":")
        plt.axhline(t, color="grey", lw=0.6, ls=":")
    plt.xlabel("Measured residue cover (%)")
    plt.ylabel("Predicted residue cover (%)")
    plt.title(f"Test set ({len(idx_test)} photos): MAE {mae:.1f} %, R² {r2:.2f}")
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(out / "measured_vs_predicted.png", dpi=150)
    plt.close()

    cm = confusion_matrix(to_class(y_test), to_class(pred), labels=CLASSES)
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(cmap="Greens")
    plt.title(f"Residue class, test set (accuracy {acc:.2f})")
    plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close()

    joblib.dump(model, out / "model.joblib")
    imp = pd.Series(model.feature_importances_, index=REAL_FEATURE_NAMES).nlargest(10).sort_values()
    imp.plot.barh(color="#4a7c59", figsize=(6, 4.5))
    plt.title("Top 10 features (real photos)")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(out / "feature_importance.png", dpi=150)
    plt.close()

    plt.figure(figsize=(5, 4.5))
    plt.scatter(df["fGV"] * 100, df["green_cover"], s=14, alpha=0.6, color="#3a9d23")
    plt.xlabel("Measured green vegetation (%)")
    plt.ylabel("Detected green pixels, ExG (%)")
    plt.title(f"Green plant detection, r = {gv_r:.2f}")
    plt.tight_layout()
    plt.savefig(out / "green_cover_check.png", dpi=150)
    plt.close()

    # examples: 3 best and 3 worst test predictions
    test_df["err"] = np.abs(test_df["pred_residue"] - test_df["fR"] * 100)
    picks = pd.concat([test_df.nsmallest(3, "err"), test_df.nlargest(3, "err")])
    tiles = []
    for _, r in picks.iterrows():
        small = prepare(cv2.imread(str(data / "images" / r.photo_id)))
        gm = green_mask(small)
        small[gm > 0] = (0.5 * small[gm > 0] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
        tile = cv2.resize(small, (320, 240))
        cv2.rectangle(tile, (0, 0), (320, 22), (0, 0, 0), -1)
        cv2.putText(tile, f"measured {r.fR * 100:.0f}%  predicted {r.pred_residue:.0f}%",
                    (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    cv2.imwrite(str(out / "examples.png"),
                np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))

    print(f"\nSaved results to {out}/")


if __name__ == "__main__":
    main()
