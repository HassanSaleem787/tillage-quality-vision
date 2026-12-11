"""
Feature extraction: turn one soil image into numbers that describe
tillage quality.

Features
--------
residue_cover      % of the image covered by crop residue (straw)
clod_count         number of soil clods found
clod_mean_area     mean clod size in pixels
clod_cover         % of the image covered by clods
edge_density       % of pixels that are edges (Canny) -> rough surface = many edges
laplacian_var      sharpness / roughness of the surface texture
glcm_contrast      texture contrast (gray-level co-occurrence matrix)
glcm_homogeneity   texture smoothness (high = smooth, even soil)
"""
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

FEATURE_NAMES = [
    "residue_cover", "clod_count", "clod_mean_area", "clod_cover",
    "edge_density", "laplacian_var", "glcm_contrast", "glcm_homogeneity",
]

MIN_CLOD_AREA = 40  # px, smaller blobs are treated as noise
CLOD_RATIO = 1.18   # clod must be 18% brighter than the median soil


def residue_mask(img_bgr: np.ndarray) -> np.ndarray:
    """Straw is bright and yellow; soil is darker and brown.
    Threshold in HSV color space, because there color (H) and
    brightness (V) are separate."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    v_thr = max(140, np.percentile(v, 50) + 45)  # adapts to image brightness
    mask = (h >= 15) & (h <= 40) & (s >= 50) & (v >= v_thr)
    mask = mask.astype(np.uint8) * 255
    # remove single-pixel noise
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return mask


def clod_mask(img_bgr: np.ndarray, residue: np.ndarray) -> np.ndarray:
    """Clods are lighter lumps on darker soil. Blur to remove fine grain,
    then keep pixels clearly brighter (CLOD_RATIO x) than the typical soil.
    A ratio (not a fixed number) keeps it working in bright and dark light."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (11, 11), 0)
    soil_level = np.median(gray[residue == 0])      # ignore straw pixels
    thr = soil_level * CLOD_RATIO
    mask = ((gray > thr) & (residue == 0)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return mask


def clod_contours(mask: np.ndarray):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c for c in contours if cv2.contourArea(c) >= MIN_CLOD_AREA]


def extract_features(img_bgr: np.ndarray) -> dict:
    total = img_bgr.shape[0] * img_bgr.shape[1]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    res = residue_mask(img_bgr)
    clods = clod_contours(clod_mask(img_bgr, res))
    areas = [cv2.contourArea(c) for c in clods]

    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)

    glcm = graycomatrix(gray // 8, distances=[2], angles=[0, np.pi / 2],
                        levels=32, symmetric=True, normed=True)

    return {
        "residue_cover": 100 * np.count_nonzero(res) / total,
        "clod_count": len(clods),
        "clod_mean_area": float(np.mean(areas)) if areas else 0.0,
        "clod_cover": 100 * float(np.sum(areas)) / total,
        "edge_density": 100 * np.count_nonzero(edges) / total,
        "laplacian_var": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "glcm_contrast": float(graycoprops(glcm, "contrast").mean()),
        "glcm_homogeneity": float(graycoprops(glcm, "homogeneity").mean()),
    }


def draw_overlay(img_bgr: np.ndarray) -> np.ndarray:
    """Visual check: residue in green, clods outlined in red."""
    res = residue_mask(img_bgr)
    clods = clod_contours(clod_mask(img_bgr, res))
    out = img_bgr.copy()
    out[res > 0] = (0.4 * out[res > 0] + 0.6 * np.array([0, 255, 0])).astype(np.uint8)
    cv2.drawContours(out, clods, -1, (0, 0, 255), 1)
    return out
