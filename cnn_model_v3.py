"""
cnn_model.py — Leukocyte Heatmap CNN
======================================
Encoder-decoder CNN trained on synthetic DAPI images.
Input:  (1, 1, H, W) grayscale image
Output: (1, 1, H, W) heatmap — bright blobs where leukocytes are

From the heatmap we extract:
  - count      : number of leukocytes
  - positions  : (x, y) of each cell in pixels
  - radii      : estimated radius of each cell in pixels
  - confidence : model certainty per cell (0.0 – 1.0)
"""

import numpy as np
import os
import csv

np.random.seed(42)

WEIGHTS_FILE = "model_weights.npz"
IMG_SIZE     = 128
MAX_CELLS    = 6


# ── Layers ─────────────────────────────────────────────────────────────────────

class Conv2D:
    def __init__(self, in_c, out_c, k=3, p=1):
        self.p    = p
        self.k    = k
        fan_in    = in_c * k * k
        self.W    = np.random.randn(out_c, in_c, k, k) * np.sqrt(2 / fan_in)
        self.b    = np.zeros(out_c)
        self.dW   = np.zeros_like(self.W)
        self.db   = np.zeros_like(self.b)

    def forward(self, x):
        N, C, H, W = x.shape
        Co, Ci, k, _ = self.W.shape
        if self.p:
            x = np.pad(x, ((0,0),(0,0),(self.p,self.p),(self.p,self.p)))
        self.xp = x
        out = np.zeros((N, Co, H, W))
        for i in range(H):
            for j in range(W):
                out[:, :, i, j] = np.tensordot(
                    x[:, :, i:i+k, j:j+k], self.W, axes=([1,2,3],[1,2,3])
                ) + self.b
        return out

    def backward(self, dout):
        x = self.xp
        Co, Ci, k, _ = self.W.shape
        N, _, H, W   = dout.shape
        dx      = np.zeros_like(x)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        for i in range(H):
            for j in range(W):
                patch    = x[:, :, i:i+k, j:j+k]
                d        = dout[:, :, i, j]
                self.dW += np.tensordot(d, patch, axes=([0],[0]))
                dx[:, :, i:i+k, j:j+k] += np.tensordot(d, self.W, axes=([1],[0]))
        self.db += dout.sum(axis=(0,2,3))
        if self.p:
            return dx[:, :, self.p:-self.p, self.p:-self.p]
        return dx


class ReLU:
    def forward(self, x):
        self.m = x > 0
        return x * self.m
    def backward(self, d):
        return d * self.m


class Sigmoid:
    """Squashes heatmap output to [0,1]."""
    def forward(self, x):
        self.out = 1 / (1 + np.exp(-np.clip(x, -50, 50)))
        return self.out
    def backward(self, d):
        return d * self.out * (1 - self.out)


class MaxPool2D:
    def forward(self, x):
        self.x  = x
        N,C,H,W = x.shape
        out = np.zeros((N,C,H//2,W//2))
        for i in range(H//2):
            for j in range(W//2):
                out[:,:,i,j] = x[:,:,i*2:i*2+2,j*2:j*2+2].max(axis=(2,3))
        return out

    def backward(self, d):
        x  = self.x
        dx = np.zeros_like(x)
        N,C,H,W = x.shape
        for i in range(H//2):
            for j in range(W//2):
                patch = x[:,:,i*2:i*2+2,j*2:j*2+2]
                m     = patch.max(axis=(2,3), keepdims=True)
                dx[:,:,i*2:i*2+2,j*2:j*2+2] += (patch==m) * d[:,:,i,j][:,:,None,None]
        return dx


class Upsample2x:
    """Doubles spatial size — reverses MaxPool for the decoder."""
    def forward(self, x):
        self.shape = x.shape
        return np.repeat(np.repeat(x, 2, axis=2), 2, axis=3)

    def backward(self, d):
        N,C,H,W = self.shape
        dx = np.zeros(self.shape)
        for i in range(H):
            for j in range(W):
                dx[:,:,i,j] = d[:,:,i*2:i*2+2,j*2:j*2+2].sum(axis=(2,3))
        return dx


# ── Heatmap target ─────────────────────────────────────────────────────────────

def make_heatmap(cells, img_size=IMG_SIZE):
    """
    Builds a 2D gaussian heatmap from a list of (x, y, radius) cells.
    Each cell becomes a bright blob centered at (x,y).
    The CNN learns to reproduce this from the raw image.
    """
    hm     = np.zeros((img_size, img_size), dtype=np.float32)
    yy, xx = np.mgrid[0:img_size, 0:img_size]
    for (cx, cy, r) in cells:
        sigma = max(r * 0.5, 2.0)
        blob  = np.exp(-((xx-cx)**2 + (yy-cy)**2) / (2*sigma**2))
        hm    = np.maximum(hm, blob)
    return hm


# ── Model ──────────────────────────────────────────────────────────────────────

class LeukocyteCNN:
    """
    Encoder → Decoder CNN.
    Encoder shrinks the image and learns visual features.
    Decoder grows it back to original size as a heatmap.

    Input:  (N, 1, H, W)
    Output: (N, 1, H, W) — heatmap, bright where cells are
    """
    def __init__(self):
        # Encoder
        self.e1 = Conv2D(1,  16);  self.r1 = ReLU();  self.p1 = MaxPool2D()
        self.e2 = Conv2D(16, 32);  self.r2 = ReLU();  self.p2 = MaxPool2D()
        self.e3 = Conv2D(32, 64);  self.r3 = ReLU()
        # Decoder
        self.u1 = Upsample2x();    self.d1 = Conv2D(64, 32);  self.r4 = ReLU()
        self.u2 = Upsample2x();    self.d2 = Conv2D(32, 16);  self.r5 = ReLU()
        # Output — 1x1 conv → sigmoid
        self.o  = Conv2D(16, 1, k=1, p=0)
        self.s  = Sigmoid()

        self.layers = [
            self.e1, self.r1, self.p1,
            self.e2, self.r2, self.p2,
            self.e3, self.r3,
            self.u1, self.d1, self.r4,
            self.u2, self.d2, self.r5,
            self.o,  self.s,
        ]

    def forward(self, x):
        for l in self.layers:
            x = l.forward(x)
        return x   # (N, 1, H, W)

    def backward(self, d):
        for l in reversed(self.layers):
            d = l.backward(d)

    def update(self, lr):
        for l in self.layers:
            if hasattr(l, "W"):
                l.W -= lr * l.dW
                l.b -= lr * l.db


# ── Loss ───────────────────────────────────────────────────────────────────────

def heatmap_loss(pred, target):
    """
    Weighted MSE loss.
    Cell pixels are weighted 10x more than background so the model
    doesn't just learn to output all zeros.
    """
    diff   = pred - target
    weight = 1.0 + 9.0 * target
    loss   = (weight * diff**2).mean()
    grad   = 2.0 * weight * diff / diff.size
    return float(loss), grad


# ── Peak extraction ────────────────────────────────────────────────────────────

def extract_detections(heatmap, threshold=0.3, min_distance=10):
    """
    Finds local maxima in the heatmap — each peak = one leukocyte.

    Returns a list of dicts, one per cell:
        x          : pixel column (horizontal)
        y          : pixel row    (vertical)
        radius     : estimated cell radius in pixels
        confidence : peak brightness 0.0–1.0
    """
    H, W    = heatmap.shape
    peaks   = []
    visited = np.zeros_like(heatmap, dtype=bool)
    md      = min_distance

    # Collect all above-threshold pixels, sorted brightest first
    candidates = sorted(
        [(heatmap[r,c], r, c)
         for r in range(md, H-md)
         for c in range(md, W-md)
         if heatmap[r,c] > threshold],
        reverse=True
    )

    for val, r, c in candidates:
        if visited[r, c]:
            continue

        # Estimate radius: average distance to pixels at half-peak brightness
        half  = val * 0.5
        dists = [
            np.sqrt(dr**2 + dc**2)
            for dr in range(-md, md+1)
            for dc in range(-md, md+1)
            if 0 <= r+dr < H and 0 <= c+dc < W and heatmap[r+dr, c+dc] >= half
        ]
        radius = max(int(np.mean(dists)) if dists else 8, 3)

        peaks.append({
            "x":          int(c),
            "y":          int(r),
            "radius":     radius,
            "confidence": round(float(val), 3),
        })

        # Suppress neighborhood
        for dr in range(-md, md+1):
            for dc in range(-md, md+1):
                nr, nc = r+dr, c+dc
                if 0 <= nr < H and 0 <= nc < W:
                    visited[nr, nc] = True

    return peaks


# ── Image preprocessing ────────────────────────────────────────────────────────

def preprocess_image(path_or_file, size=IMG_SIZE):
    from PIL import Image as PILImage
    img = PILImage.open(path_or_file)

    # Handle 16-bit TIF
    if img.mode in ("I;16", "I"):
        arr  = np.array(img, dtype=np.float32)
        low  = np.percentile(arr, 1)
        high = np.percentile(arr, 99)
        arr  = np.clip((arr - low) / (high - low + 1e-8), 0, 1)
        img  = PILImage.fromarray((arr * 255).astype(np.uint8), mode="L")
    else:
        img = img.convert("L")

    img = img.resize((size, size))
    arr = np.array(img, dtype=np.float32) / 255.0
    return arr.reshape(1, 1, size, size)


# ── Dataset loading ────────────────────────────────────────────────────────────

def load_dataset(image_dir, csv_path, size=IMG_SIZE):
    """
    Loads images and builds heatmap targets from x,y,r labels.
    Returns X (N,1,H,W) and Y (N,1,H,W).
    """
    X, Y = [], []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            try:
                img_path = os.path.join(image_dir, row["filename"])
                x        = preprocess_image(img_path, size=size)

                scale = size / 128.0
                cells = []
                for j in range(1, MAX_CELLS + 1):
                    cx = row.get(f"x{j}", "").strip()
                    cy = row.get(f"y{j}", "").strip()
                    r  = row.get(f"r{j}", "").strip()
                    if cx and cy and r:
                        cells.append((float(cx)*scale, float(cy)*scale, float(r)*scale))

                hm = make_heatmap(cells, img_size=size).reshape(1, 1, size, size)
                X.append(x)
                Y.append(hm)
            except Exception as e:
                print(f"  Skipping {row.get('filename','?')}: {e}")

    if not X:
        return None, None

    X   = np.concatenate(X, axis=0).astype(np.float32)
    Y   = np.concatenate(Y, axis=0).astype(np.float32)
    idx = np.random.permutation(len(X))
    return X[idx], Y[idx]


# ── Save / Load ────────────────────────────────────────────────────────────────

def save_model(model, path=WEIGHTS_FILE):
    weights = {}
    i = 0
    for layer in model.layers:
        if hasattr(layer, "W"):
            weights[f"W_{i}"] = layer.W
            weights[f"b_{i}"] = layer.b
            i += 1
    np.savez(path, **weights)
    print(f"Weights saved → {path}")


def load_model(path=WEIGHTS_FILE):
    model = LeukocyteCNN()
    if not os.path.exists(path):
        print("No weights file — using fresh model.")
        return model
    data = np.load(path)
    i = 0
    for layer in model.layers:
        if hasattr(layer, "W"):
            try:
                layer.W = data[f"W_{i}"]
                layer.b = data[f"b_{i}"]
            except KeyError:
                print("Weight mismatch — resetting.")
                return LeukocyteCNN()
            i += 1
    print("Weights loaded.")
    return model