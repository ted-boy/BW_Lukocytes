"""
CNN_model_test.py — Leukocyte Heatmap CNN
==========================================
Instead of outputting a single count number, this CNN outputs a
spatial heatmap the same size as the input image.

Each leukocyte in the training data is represented as a 2D Gaussian
blob on the heatmap — bright at the cell center, fading outward.
The CNN learns to reproduce this heatmap from the raw image.

At inference time we find peaks in the predicted heatmap to get:
  - count       (how many leukocytes)
  - x, y        (where each one is)
  - radius      (estimated size)
  - confidence  (peak brightness = how sure the model is)
"""

import numpy as np
import os
import csv

np.random.seed(42)
WEIGHTS_FILE = "model_weights.npz"
IMG_SIZE     = 128


# ── Layers ─────────────────────────────────────────────────────────────────────

class Conv2D:
    def __init__(self, in_c, out_c, k=3, p=1):
        self.p   = p
        self.k   = k
        fan_in   = in_c * k * k
        self.W   = np.random.randn(out_c, in_c, k, k) * np.sqrt(2 / fan_in)
        self.b   = np.zeros(out_c)
        self.dW  = np.zeros_like(self.W)
        self.db  = np.zeros_like(self.b)

    def forward(self, x):
        self.x_in = x
        N, C, H, W = x.shape
        Co, Ci, k, _ = self.W.shape
        if self.p:
            x = np.pad(x, ((0,0),(0,0),(self.p,self.p),(self.p,self.p)))
        self.xp = x
        out = np.zeros((N, Co, H, W))
        for i in range(H):
            for j in range(W):
                patch = x[:, :, i:i+k, j:j+k]
                out[:, :, i, j] = np.tensordot(patch, self.W, axes=([1,2,3],[1,2,3])) + self.b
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
    def backward(self, dout):
        return dout * self.m


class Sigmoid:
    def forward(self, x):
        self.out = 1 / (1 + np.exp(-np.clip(x, -50, 50)))
        return self.out
    def backward(self, dout):
        return dout * self.out * (1 - self.out)


class MaxPool2D:
    def forward(self, x):
        self.x = x
        N, C, H, W = x.shape
        out = np.zeros((N, C, H//2, W//2))
        for i in range(H//2):
            for j in range(W//2):
                out[:,:,i,j] = x[:,:,i*2:i*2+2,j*2:j*2+2].max(axis=(2,3))
        return out

    def backward(self, dout):
        x  = self.x
        dx = np.zeros_like(x)
        N, C, H, W = x.shape
        for i in range(H//2):
            for j in range(W//2):
                patch = x[:,:,i*2:i*2+2,j*2:j*2+2]
                m     = patch.max(axis=(2,3), keepdims=True)
                dx[:,:,i*2:i*2+2,j*2:j*2+2] += (patch == m) * dout[:,:,i,j][:,:,None,None]
        return dx


class Upsample2x:
    """
    Doubles spatial size — reverse of MaxPool.
    Used in decoder to bring heatmap back to full image resolution.
    """
    def forward(self, x):
        self.x_shape = x.shape
        return np.repeat(np.repeat(x, 2, axis=2), 2, axis=3)

    def backward(self, dout):
        N, C, H, W = self.x_shape
        dx = np.zeros(self.x_shape)
        for i in range(H):
            for j in range(W):
                dx[:,:,i,j] = dout[:,:,i*2:i*2+2,j*2:j*2+2].sum(axis=(2,3))
        return dx


# ── Heatmap target ─────────────────────────────────────────────────────────────

def make_heatmap(cells, img_size=IMG_SIZE, sigma_scale=0.5):
    """
    Builds a target heatmap from cell locations.
    Each cell = a gaussian blob centered at (x, y) with spread ~ radius.
    """
    heatmap = np.zeros((img_size, img_size), dtype=np.float32)
    yy, xx  = np.mgrid[0:img_size, 0:img_size]
    for (cx, cy, r) in cells:
        sigma   = max(r * sigma_scale, 2.0)
        blob    = np.exp(-((xx - cx)**2 + (yy - cy)**2) / (2 * sigma**2))
        heatmap = np.maximum(heatmap, blob)
    return heatmap


# ── Model ──────────────────────────────────────────────────────────────────────

class LeukocyteCNN:
    """
    Encoder-decoder CNN — input image → heatmap of same size.

    Encoder shrinks and learns features.
    Decoder grows back and outputs where cells are.
    """
    def __init__(self):
        self.enc1  = Conv2D(1,  16)
        self.rel1  = ReLU()
        self.pool1 = MaxPool2D()

        self.enc2  = Conv2D(16, 32)
        self.rel2  = ReLU()
        self.pool2 = MaxPool2D()

        self.enc3  = Conv2D(32, 64)
        self.rel3  = ReLU()

        self.up1   = Upsample2x()
        self.dec1  = Conv2D(64, 32)
        self.rel4  = ReLU()

        self.up2   = Upsample2x()
        self.dec2  = Conv2D(32, 16)
        self.rel5  = ReLU()

        self.out   = Conv2D(16, 1, k=1, p=0)
        self.sig   = Sigmoid()

        self.layers = [
            self.enc1, self.rel1, self.pool1,
            self.enc2, self.rel2, self.pool2,
            self.enc3, self.rel3,
            self.up1,  self.dec1, self.rel4,
            self.up2,  self.dec2, self.rel5,
            self.out,  self.sig,
        ]

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x  # (N, 1, H, W)

    def backward(self, d):
        for layer in reversed(self.layers):
            d = layer.backward(d)

    def update(self, lr):
        for layer in self.layers:
            if hasattr(layer, "W"):
                layer.W -= lr * layer.dW
                layer.b -= lr * layer.db


# ── Loss ───────────────────────────────────────────────────────────────────────

def heatmap_loss(pred, target):
    """
    Weighted MSE — foreground pixels (cells) weighted 10x more than background
    so the model doesn't just learn to predict all zeros.
    """
    diff   = pred - target
    weight = 1.0 + 9.0 * target
    loss   = (weight * diff**2).mean()
    dout   = 2 * weight * diff / diff.size
    return loss, dout


# ── Peak extraction ────────────────────────────────────────────────────────────

def extract_peaks(heatmap, threshold=0.3, min_distance=10):
    """
    Finds local maxima in heatmap — each peak = one leukocyte.

    Returns list of dicts:
        x, y        — pixel location
        confidence  — 0.0 to 1.0
        radius      — estimated cell radius in pixels
    """
    H, W    = heatmap.shape
    peaks   = []
    visited = np.zeros_like(heatmap, dtype=bool)

    candidates = [
        (heatmap[r, c], r, c)
        for r in range(min_distance, H - min_distance)
        for c in range(min_distance, W - min_distance)
        if heatmap[r, c] > threshold
    ]
    candidates.sort(reverse=True)

    for val, r, c in candidates:
        if visited[r, c]:
            continue

        # Estimate radius from blob half-width
        half  = val * 0.5
        dists = []
        for dr in range(-min_distance, min_distance + 1):
            for dc in range(-min_distance, min_distance + 1):
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W and heatmap[nr, nc] >= half:
                    dists.append(np.sqrt(dr**2 + dc**2))
        radius = int(np.mean(dists)) if dists else 8

        peaks.append({
            "x":          c,
            "y":          r,
            "confidence": round(float(val), 3),
            "radius":     radius,
        })

        # Mark neighborhood as visited
        for dr in range(-min_distance, min_distance + 1):
            for dc in range(-min_distance, min_distance + 1):
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W:
                    visited[nr, nc] = True

    return peaks


# ── Data ───────────────────────────────────────────────────────────────────────

def preprocess_image(path_or_file, size=IMG_SIZE):
    from PIL import Image as PILImage
    img = PILImage.open(path_or_file).convert("L").resize((size, size))
    arr = np.array(img, dtype=np.float32) / 255.0
    return arr.reshape(1, 1, size, size)


def load_dataset(image_dir, csv_path, size=IMG_SIZE):
    """
    Loads images and builds heatmap targets from x,y,r columns in labels.csv.
    """
    X, Y = [], []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            try:
                img_path = os.path.join(image_dir, row["filename"])
                x        = preprocess_image(img_path, size=size)

                cells = []
                for j in range(1, 11):
                    cx = row.get(f"x{j}", "").strip()
                    cy = row.get(f"y{j}", "").strip()
                    r  = row.get(f"r{j}", "").strip()
                    if cx and cy and r:
                        scale = size / 128.0
                        cells.append((float(cx)*scale, float(cy)*scale, float(r)*scale))

                heatmap = make_heatmap(cells, img_size=size)
                X.append(x)
                Y.append(heatmap.reshape(1, 1, size, size))
            except Exception as e:
                print(f"  Skipping {row.get('filename','?')}: {e}")

    if not X:
        return None, None

    X   = np.concatenate(X, axis=0)
    Y   = np.concatenate(Y, axis=0)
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
    print(f"Model saved to {path}")


def load_model(path=WEIGHTS_FILE):
    model = LeukocyteCNN()
    if not os.path.exists(path):
        print("No weights file found. Using fresh model.")
        return model
    data = np.load(path)
    i = 0
    for layer in model.layers:
        if hasattr(layer, "W"):
            try:
                layer.W = data[f"W_{i}"]
                layer.b = data[f"b_{i}"]
            except KeyError:
                print("Weight mismatch — resetting model")
                return LeukocyteCNN()
            i += 1
    print("Model loaded.")
    return model