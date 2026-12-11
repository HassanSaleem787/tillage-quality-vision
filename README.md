# Tillage Quality Vision

Camera-based assessment of **soil tillage quality** with image processing (OpenCV)
and machine learning (scikit-learn, optional PyTorch).

The project has two parts:

| Part | Data | Task |
|---|---|---|
| **1. Real field photos** | USGS ground-cover photos with measured values | Predict **crop residue cover (%)** and green plant cover |
| **2. Synthetic demo** | 360 generated soil images | Detect **clods + residue**, classify good / medium / poor |

---

## Part 1: Real field photos

### Data
USGS data release *"Crop Residue Cover In-Field Photographs, WorldView-3 Spectral Indices,
and Derived Residue Maps for Maryland, USA, 2015–2022"*, license CC0
([doi.org/10.5066/P13DX6FS](https://doi.org/10.5066/P13DX6FS)).
Each photo is top-down and has **measured** fractions of residue, green vegetation and soil
(labelled by USGS with a point grid in the SamplePoint software).

- **All photos** of the dataset are used; **32 duplicate photos** (same file, two names) are removed → **861 photos**
- Classes from measured residue: **low** ≤ 15 %, **medium** 15–30 %, **high** > 30 %
  (30 % is the usual limit for *conservation tillage*)

### Method
Dry straw and dry soil have almost the **same color**, so a color threshold does not work.
The difference is **texture**: straw = many thin lines and edges, soil = smoother.

```
photo ─► crop borders + resize ─► 28 features ─► Random Forest regression ─► residue % ─► class
          (date stamp, feet)       color (Lab, HSV), green index (ExG),
                                   edges, local contrast, GLCM, LBP
```

### Evaluation
- **Main test – 80 / 20 split:** 80 % of the photos train the model, 20 % are kept for testing
  (stratified: same mix of low / medium / high in both parts).
- **Extra check – leave-date-out:** in a random split, photos of the same field can be in train
  and test. Here one whole survey date is held out each time → like a **new field** (stricter test).

Results of the last run are in [`results/real/report.txt`](results/real/report.txt).

**861 photos** after removing 32 duplicates: low 198, medium 150, high 513 (imbalanced → stratified split).

| Test | MAE (residue %) | R² | Class accuracy |
|---|---|---|---|
| Baseline (always guess the mean) | 30.0 | – | – |
| **80 / 20 split** (688 train / 173 test) | **7.7** | **0.90** | **0.86** |
| Leave-date-out (new field) | 13.8 | 0.69 | 0.74 |

Per class on the test set (correct / total): **low 30/40 (75 %)**, **medium 20/30 (67 %)**, **high 99/103 (96 %)**.
Average over the 3 classes (balanced accuracy): **0.79** – lower than 0.86 because most test photos are "high".

Green plant detection (Excess Green index) vs. measured green vegetation: **r = 0.86**.

| Measured vs predicted (test set) | Classes (test set) |
|---|---|
| ![mvp](results/real/measured_vs_predicted.png) | ![cm](results/real/confusion_matrix.png) |

![examples](results/real/examples.png)
*Top: best test predictions. Bottom: worst. Green = detected plants.*

### What I learned from the errors
- **Low vs high is easy**: only 1 of 143 low/high test photos was mixed up. **Medium (15–30 %) is hard**: it is a narrow band and has the fewest photos.
- **More data helped a lot:** 150 → 861 photos lowered the test error from 10.9 to 7.7 %-points.
- Big errors happen with **old, broken-down residue** that looks like soil (bottom right),
  and with **light straw on light soil** (bottom left).
- Results drop from the 80/20 split to leave-date-out → the model partly learns
  "what this field looks like". More fields and dates are needed.
- Data quality: the dataset has duplicate photos under different names. They must be removed,
  otherwise the same photo is in train and test.

---

## Part 2: Synthetic demo (clods + residue)

Synthetic top-down images: brown soil, light **clods** with shadow, yellow **straw**.

- Residue: HSV color threshold. Clods: brightness threshold + contours (count, size, area)
- Texture: Canny edge density, Laplacian, GLCM
- Random Forest, 3 classes: **test accuracy 0.97**, 5-fold CV 0.96 ± 0.04

![synthetic](results/examples.png)
*Green = residue, red = clods.*

| Confusion matrix | Feature importance |
|---|---|
| ![cm](results/confusion_matrix.png) | ![fi](results/feature_importance.png) |

The synthetic part shows the clod-detection idea. Real clod images with labels would be needed to test it.

---

## How to run

**Easiest:** open `tillage_quality_walkthrough.ipynb` in Jupyter and run the cells from top to bottom.

Or from the command line:

```bash
pip install -r requirements.txt

# Part 1: real photos (download the USGS photos + CSV first)
python src/prepare_real_data.py --csv path/to/fractional_crop_residue_gv_soil_lon_lat_photo_v5_FINAL_with_reflectance_indices.csv \
                                --photos path/to/GroundCoverPhotographs      # all photos, 80/20 split
cd src && python train_real.py --data ../data/real --out ../results/real && cd ..
python src/analyze_real_image.py data/real/images/IMG_0401.JPG

# Part 2: synthetic demo
python src/generate_synthetic_data.py
python src/train_classifier.py --data data/synthetic
python src/analyze_image.py data/synthetic/poor/poor_004.png

# optional: CNN (needs torch + torchvision)
python src/train_cnn.py --data data/synthetic --epochs 10
```

## Project structure

```
src/prepare_real_data.py       real data: match CSV + photos, remove duplicates, classes, resize (all photos)
src/real_features.py           real data: color + texture + green features
src/train_real.py              real data: regression, 80/20 test + leave-date-out, plots
src/analyze_real_image.py      real data: predict one photo
src/generate_synthetic_data.py synthetic soil images
src/features.py                synthetic: residue + clod detection
src/train_classifier.py        synthetic: Random Forest classifier
src/analyze_image.py           synthetic: analyze one image
src/train_cnn.py               optional ResNet18 fine-tuning
results/real/                  real-data results
results/                       synthetic results
```

## Next steps
1. More fields and survey dates (the model must work on new fields)
2. Pixel-level labels (residue / soil / plant) → segmentation model (e.g. U-Net)
3. Fine-tune a CNN on the real photos and compare with the Random Forest
4. Real images of clods after tillage to test Part 2 on real data
