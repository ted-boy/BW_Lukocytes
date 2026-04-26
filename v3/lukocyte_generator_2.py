"""
leukocyte_generator.py
=======================
Generates synthetic DAPI-style leukocyte images for training.
Each image has 1-6 cells (neutrophils or lymphocytes) on a dark background.

Output:
    leukocyte_dataset/
        cell_000000.png
        cell_000001.png
        ...
        labels.csv   ← filename, count, x1,y1,r1, x2,y2,r2, ... x6,y6,r6

Usage:
    python leukocyte_generator.py
    python leukocyte_generator.py --n 10000 --size 128 --out my_dataset
"""

import os
import csv
import random
import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# ── Config ─────────────────────────────────────────────────────────────────────

MAX_CELLS  = 6     # max cells per image (determines CSV column count)
IMG_SIZE   = 128   # default image size in pixels


# ── Cell drawing ───────────────────────────────────────────────────────────────

def draw_neutrophil(draw, img_size):
    """
    Multi-lobed nucleus — bright irregular blob.
    Returns (cx, cy, radius).
    """
    margin = 20
    cx = random.randint(margin, img_size - margin)
    cy = random.randint(margin, img_size - margin)
    r  = random.randint(6, 12)

    for _ in range(random.randint(2, 4)):
        ox = random.randint(-5, 5)
        oy = random.randint(-5, 5)
        draw.ellipse(
            [cx+ox-r, cy+oy-r, cx+ox+r, cy+oy+r],
            fill=random.randint(180, 255)
        )
    return cx, cy, r + 6  # effective radius covers all lobes


def draw_lymphocyte(draw, img_size):
    """
    Single round nucleus — clean bright circle.
    Returns (cx, cy, radius).
    """
    margin = 20
    cx = random.randint(margin, img_size - margin)
    cy = random.randint(margin, img_size - margin)
    r  = random.randint(8, 16)
    draw.ellipse([cx-r, cy-r, cx+r, cy+r], fill=random.randint(200, 255))
    return cx, cy, r


# ── Image effects ──────────────────────────────────────────────────────────────

def add_vignetting(arr, img_size):
    x = np.linspace(-1, 1, img_size)
    y = np.linspace(-1, 1, img_size)
    xv, yv   = np.meshgrid(x, y)
    vignette = 1 - 0.4 * (xv**2 + yv**2)
    return arr * vignette


def add_noise(arr):
    gaussian = np.random.normal(0, 8, arr.shape)
    speckle  = arr * np.random.normal(0, 0.05, arr.shape)
    return arr + gaussian + speckle


# ── Image generation ───────────────────────────────────────────────────────────

def generate_image(img_size=IMG_SIZE):
    """
    Returns (PIL image, list of (cx, cy, radius) for each cell).
    """
    base = np.ones((img_size, img_size)) * random.randint(5, 20)
    img  = Image.fromarray(base.astype(np.uint8), mode="L")
    draw = ImageDraw.Draw(img)

    n_cells = random.randint(1, MAX_CELLS)
    cells   = []

    for _ in range(n_cells):
        if random.random() < 0.6:
            cx, cy, r = draw_neutrophil(draw, img_size)
        else:
            cx, cy, r = draw_lymphocyte(draw, img_size)
        cells.append((cx, cy, r))

    # Microscope optical blur
    img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(1.2, 2.5)))

    arr = np.array(img).astype(np.float32)
    arr = add_vignetting(arr, img_size)
    arr = add_noise(arr)

    # Occasional motion blur
    if random.random() < 0.2:
        tmp = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
        tmp = tmp.filter(ImageFilter.GaussianBlur(radius=random.uniform(2, 3)))
        arr = np.array(tmp).astype(np.float32)

    final = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
    return final, cells


# ── Main ───────────────────────────────────────────────────────────────────────

def generate_dataset(n=100, img_size=IMG_SIZE, out_dir="leukocyte_dataset"):
    os.makedirs(out_dir, exist_ok=True)

    # CSV header — up to MAX_CELLS cells per row
    header = ["filename", "count"]
    for i in range(1, MAX_CELLS + 1):
        header += [f"x{i}", f"y{i}", f"r{i}"]

    csv_path = os.path.join(out_dir, "labels.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for i in range(n):
            img, cells = generate_image(img_size=img_size)
            filename   = f"cell_{i:06d}.png"
            img.save(os.path.join(out_dir, filename))

            row = [filename, len(cells)]
            for j in range(MAX_CELLS):
                if j < len(cells):
                    cx, cy, r = cells[j]
                    row += [cx, cy, r]
                else:
                    row += ["", "", ""]
            writer.writerow(row)

            if (i + 1) % 1000 == 0 or i == 0:
                print(f"  {i+1}/{n} images generated")

    print(f"\nDone. {n} images saved to '{out_dir}/'")
    print(f"Labels: {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n",    type=int, default=100,                  help="Number of images")
    parser.add_argument("--size", type=int, default=IMG_SIZE,             help="Image size in pixels")
    parser.add_argument("--out",  type=str, default="leukocyte_dataset",  help="Output folder")
    args = parser.parse_args()
    generate_dataset(n=args.n, img_size=args.size, out_dir=args.out)