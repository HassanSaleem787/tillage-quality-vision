"""
Generate synthetic top-down images of tilled soil.

Why synthetic data?
    Real field images are not always available. These images let the full
    pipeline run end-to-end. Replace them later with real photos
    (same folder layout: data/<dataset>/<good|medium|poor>/*.png).

Each image has three things that tillage quality depends on:
    1. Soil background (brown, noisy texture)
    2. Clods (soil lumps): light blobs with a dark shadow
    3. Crop residue (straw): thin bright-yellow lines

Quality classes (ranges overlap on purpose, like in real life):
    good   -> few, small clods, little residue
    medium -> more and bigger clods, more residue
    poor   -> many large clods, lots of residue
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

IMG_SIZE = 256

# class -> (number of clods, clod radius range in px, number of straws)
CLASS_PARAMS = {
    "good":   {"clods": (0, 10),  "radius": (4, 14),  "straws": (5, 45)},
    "medium": {"clods": (5, 20),  "radius": (7, 20),  "straws": (20, 75)},
    "poor":   {"clods": (12, 28), "radius": (10, 26), "straws": (40, 110)},
}


def soil_background(rng: np.random.Generator) -> np.ndarray:
    """Brown soil with multi-scale noise texture."""
    base_bgr = np.array([40, 70, 110], dtype=np.float32)
    base_bgr += rng.normal(0, 6, 3)  # small color change per image
    img = np.ones((IMG_SIZE, IMG_SIZE, 3), np.float32) * base_bgr

    # add noise at several scales -> natural-looking soil grain
    for ksize, strength in [(0, 10), (5, 8), (15, 6)]:
        noise = rng.normal(0, 1, (IMG_SIZE, IMG_SIZE)).astype(np.float32)
        if ksize > 0:
            noise = cv2.GaussianBlur(noise, (ksize, ksize), 0)
            noise /= noise.std() + 1e-6
        img += noise[..., None] * strength
    return img


def add_clods(img, rng, n, r_min, r_max):
    """Draw clods: dark shadow first, then a lighter lump on top."""
    for _ in range(n):
        cx, cy = rng.integers(0, IMG_SIZE, 2)
        ax = int(rng.integers(r_min, r_max + 1))
        ay = int(ax * rng.uniform(0.6, 1.0))
        angle = float(rng.uniform(0, 180))
        # shadow (light comes from top-left -> shadow to bottom-right)
        shift = max(2, ax // 4)
        cv2.ellipse(img, (int(cx + shift), int(cy + shift)), (ax, ay), angle,
                    0, 360, (20, 35, 60), -1)
        # clod body (dry soil on top is lighter)
        light = rng.uniform(1.15, 1.35)
        color = tuple(float(c) for c in np.array([45, 80, 125]) * light)
        cv2.ellipse(img, (int(cx), int(cy)), (ax, ay), angle, 0, 360, color, -1)
    return img


def add_residue(img, rng, n):
    """Draw straw pieces as thin bright-yellow line segments."""
    for _ in range(n):
        x1, y1 = rng.integers(0, IMG_SIZE, 2)
        length = rng.integers(10, 45)
        angle = rng.uniform(0, 2 * np.pi)
        x2 = int(x1 + length * np.cos(angle))
        y2 = int(y1 + length * np.sin(angle))
        shade = rng.uniform(0.85, 1.05)
        color = tuple(float(c) for c in np.array([120, 190, 215]) * shade)
        thickness = int(rng.integers(1, 4))
        cv2.line(img, (int(x1), int(y1)), (x2, y2), color, thickness, cv2.LINE_AA)
    return img


def make_image(cls: str, rng: np.random.Generator) -> np.ndarray:
    p = CLASS_PARAMS[cls]
    img = soil_background(rng)
    img = add_clods(img, rng, int(rng.integers(*p["clods"])), *p["radius"])
    img = add_residue(img, rng, int(rng.integers(*p["straws"])))

    # camera effects: slight blur, sensor noise, lighting change
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img += rng.normal(0, 3, img.shape).astype(np.float32)
    img *= rng.uniform(0.85, 1.15)
    return np.clip(img, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/synthetic", help="output folder")
    ap.add_argument("--per-class", type=int, default=120, help="images per class")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    for cls in CLASS_PARAMS:
        (out / cls).mkdir(parents=True, exist_ok=True)
        for i in range(args.per_class):
            cv2.imwrite(str(out / cls / f"{cls}_{i:03d}.png"), make_image(cls, rng))
    print(f"Saved {args.per_class * len(CLASS_PARAMS)} images to {out}/")


if __name__ == "__main__":
    main()
