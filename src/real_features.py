"""
Feature extraction for REAL field photos (USGS ground-cover photos).

Why other features than for the synthetic images?
    In real photos, dry straw and dry soil have almost the same color
    (both light brown). A simple color threshold does not work.
    What is different is the TEXTURE: straw = many thin lines and sharp
    edges, soil = smoother surface. So we mostly measure texture.

Feature groups
    green_cover          % green plant pixels (Excess Green index)
    L/a/b, S/V           mean and spread of color (Lab and HSV color spaces)
    edge_density         % edge pixels (Canny)
    laplacian_var        sharpness of fine details
    local_std_mean       average local contrast (7x7 window)
    glcm_*               texture statistics (gray-level co-occurrence matrix)
    lbp_0 ... lbp_9      Local Binary Pattern histogram (micro-texture)
"""
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

WORK_WIDTH = 500      # all images are resized to this width -> same scale
CROP = 0.10           # cut 10% at each border (removes date stamps, feet, shadows)
EXG_THRESHOLD = 0.10  # Excess Green above this = green plant


def prepare(img_bgr: np.ndarray) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    img = img_bgr[int(CROP * h):int((1 - CROP) * h), int(CROP * w):int((1 - CROP) * w)]
    scale = WORK_WIDTH / img.shape[1]
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def green_mask(img_bgr: np.ndarray) -> np.ndarray:
    """Excess Green: ExG = (2G - R - B) / (R + G + B).
    Plants reflect much more green than red/blue -> high ExG."""
    b, g, r = [c.astype(np.float32) for c in cv2.split(img_bgr)]
    exg = (2 * g - r - b) / (r + g + b + 1)
    return (exg > EXG_THRESHOLD).astype(np.uint8) * 255


def extract_real_features(img_bgr: np.ndarray) -> dict:
    img = prepare(img_bgr)
    f = {"green_cover": 100 * np.mean(green_mask(img) > 0)}

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    for name, ch in [("L", lab[..., 0]), ("a", lab[..., 1]), ("b", lab[..., 2]),
                     ("S", hsv[..., 1]), ("V", hsv[..., 2])]:
        f[f"{name}_mean"] = float(ch.mean())
        f[f"{name}_std"] = float(ch.std())

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f["edge_density"] = 100 * np.mean(cv2.Canny(gray, 60, 150) > 0)
    f["laplacian_var"] = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    g = gray.astype(np.float32)
    mean = cv2.blur(g, (7, 7))
    local_std = np.sqrt(np.maximum(cv2.blur(g * g, (7, 7)) - mean * mean, 0))
    f["local_std_mean"] = float(local_std.mean())

    glcm = graycomatrix(gray // 8, distances=[1, 3],
                        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=32, symmetric=True, normed=True)
    for prop in ["contrast", "homogeneity", "energy", "correlation"]:
        f[f"glcm_{prop}"] = float(graycoprops(glcm, prop).mean())

    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    hist = np.bincount(lbp.astype(int).ravel(), minlength=10) / lbp.size
    for i, v in enumerate(hist):
        f[f"lbp_{i}"] = float(v)
    return f


REAL_FEATURE_NAMES = list(extract_real_features(np.zeros((100, 100, 3), np.uint8)).keys())
