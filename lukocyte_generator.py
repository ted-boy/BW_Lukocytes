import os
import numpy as np
import random
import csv
from PIL import Image, ImageDraw, ImageFilter

OUTPUT_DIR = "leukocyte_dataset"
NUM_IMAGES = 100
IMG_SIZE   = 128

os.makedirs(OUTPUT_DIR, exist_ok=True)

labels_file = open(os.path.join(OUTPUT_DIR, "labels.csv"), "w", newline="")
writer = csv.writer(labels_file)
# Each row: filename, count, then up to 10 cells as x1,y1,r1,x2,y2,r2,...
# Unused cell slots are left empty
writer.writerow(["filename", "count",
                 "x1","y1","r1", "x2","y2","r2", "x3","y3","r3",
                 "x4","y4","r4", "x5","y5","r5",
                 "x6","y6","r6", "x7","y7","r7", "x8","y8","r8",
                 "x9","y9","r9", "x10","y10","r10"])


def draw_neutrophil(draw):
    """Multi-lobed nucleus. Returns (cx, cy, radius) of the overall cell."""
    x = random.randint(20, IMG_SIZE - 20)
    y = random.randint(20, IMG_SIZE - 20)

    lobes  = random.randint(2, 4)
    radius = random.randint(6, 10)

    for _ in range(lobes):
        ox = random.randint(-5, 5)
        oy = random.randint(-5, 5)
        draw.ellipse(
            [x+ox-radius, y+oy-radius, x+ox+radius, y+oy+radius],
            fill=random.randint(180, 255),
        )

    return x, y, radius + 5   # +5 to cover all lobes


def draw_lymphocyte(draw):
    """Single round nucleus. Returns (cx, cy, radius)."""
    x = random.randint(20, IMG_SIZE - 20)
    y = random.randint(20, IMG_SIZE - 20)
    r = random.randint(8, 14)
    draw.ellipse([x-r, y-r, x+r, y+r], fill=random.randint(200, 255))
    return x, y, r


def add_vignetting(arr):
    x  = np.linspace(-1, 1, IMG_SIZE)
    y  = np.linspace(-1, 1, IMG_SIZE)
    xv, yv = np.meshgrid(x, y)
    vignette = 1 - 0.4 * (xv**2 + yv**2)
    return arr * vignette


def add_noise(arr):
    gaussian = np.random.normal(0, 8, arr.shape)
    speckle  = arr * np.random.normal(0, 0.05, arr.shape)
    return arr + gaussian + speckle


def generate_image():
    base = np.ones((IMG_SIZE, IMG_SIZE)) * random.randint(5, 20)
    img  = Image.fromarray(base.astype(np.uint8))
    draw = ImageDraw.Draw(img)

    count = random.randint(1, 5)
    cells = []   # list of (x, y, radius)

    for _ in range(count):
        if random.random() < 0.6:
            cx, cy, r = draw_neutrophil(draw)
        else:
            cx, cy, r = draw_lymphocyte(draw)
        cells.append((cx, cy, r))

    # Blur (microscope effect)
    img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(1.2, 2.5)))

    arr = np.array(img).astype(np.float32)
    arr = add_vignetting(arr)
    arr = add_noise(arr)

    # Motion blur (rare)
    if random.random() < 0.2:
        img_temp = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        img_temp = img_temp.filter(ImageFilter.GaussianBlur(radius=random.uniform(2, 3)))
        arr = np.array(img_temp)

    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), count, cells


# ── Main loop ──────────────────────────────────────────────────────────────────

for i in range(NUM_IMAGES):
    img, count, cells = generate_image()
    filename = f"cell_{i:06d}.png"
    img.save(os.path.join(OUTPUT_DIR, filename))

    # Build row — pad unused cell slots with empty strings
    row = [filename, count]
    for j in range(10):
        if j < len(cells):
            cx, cy, r = cells[j]
            row += [cx, cy, r]
        else:
            row += ["", "", ""]

    writer.writerow(row)

    if i % 1000 == 0:
        print(f"{i} images generated...")

labels_file.close()
print("Done.")