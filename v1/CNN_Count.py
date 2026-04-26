"""
cnn_count.py — Leukocyte Counting CNN
=======================================
Simple CNN that outputs a single number: how many leukocytes are in the image.
No positions, no radii. Just the count.

Architecture:
    Conv layers → GlobalAvgPool → FC layers → single output (count)

Loss: MSE between predicted count and true count
"""

import numpy as np
import os
import csv

np.random.seed(42)

WEIGHTS_FILE = "count_weights.npz"
IMG_SIZE     = 128
MAX_CELLS    = 6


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
        N, C, H, W = x.shape
        Co, Ci, k, _ = self.W.shape
        if self.p:
            x = np.pad(x, ((0,0),(0,0),(self.p,self.p),(self.p,self.p)))
        self.xp = x
        out = np.zeros((N, Co, H, W))
        for i in range(H):
            for j in range(W):
                out[:,:,i,j] = np.tensordot(x[:,:,i:i+k,j:j+k], self.W, axes=([1,2,3],[1,2,3])) + self.b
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
                patch    = x[:,:,i:i+k,j:j+k]
                d        = dout[:,:,i,j]
                self.dW += np.tensordot(d, patch, axes=([0],[0]))
                dx[:,:,i:i+k,j:j+k] += np.tensordot(d, self.W, axes=([1],[0]))
        self.db += dout.sum(axis=(0,2,3))
        if self.p:
            return dx[:,:,self.p:-self.p,self.p:-self.p]
        return dx


class ReLU:
    def forward(self, x):
        self.m = x > 0
        return x * self.m
    def backward(self, d):
        return d * self.m


class MaxPool2D:
    def forward(self, x):
        self.x = x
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
                dx[:,:,i*2:i*2+2,j*2:j*2+2] += (patch==m)*d[:,:,i,j][:,:,None,None]
        return dx


class GlobalAvgPool:
    def forward(self, x):
        self.shape = x.shape
        return x.mean(axis=(2,3))
    def backward(self, d):
        N,C,H,W = self.shape
        return np.ones(self.shape) * d[:,:,None,None] / (H*W)


class Linear:
    def __init__(self, inp, out):
        self.W  = np.random.randn(inp, out) * np.sqrt(2/inp)
        self.b  = np.zeros(out)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
    def forward(self, x):
        self.x = x
        return x @ self.W + self.b
    def backward(self, d):
        self.dW = self.x.T @ d
        self.db = d.sum(axis=0)
        return d @ self.W.T


class ReLUClamp:
    """ReLU that also clamps output to [0, MAX_CELLS] so count stays sensible."""
    def forward(self, x):
        self.x = x
        return np.clip(x, 0, MAX_CELLS)
    def backward(self, d):
        mask = (self.x > 0) & (self.x < MAX_CELLS)
        return d * mask


# ── Loss ───────────────────────────────────────────────────────────────────────

def count_loss(pred, target):
    """
    Simple MSE between predicted count and true count.
    pred:   (N, 1)
    target: (N,)
    """
    pred   = pred.flatten()
    target = target.flatten()
    diff   = pred - target
    loss   = (diff**2).mean()
    grad   = (2 * diff / len(diff)).reshape(-1, 1)
    return float(loss), grad


# ── Model ──────────────────────────────────────────────────────────────────────

class CountCNN:
    """
    Input:  (N, 1, H, W)
    Output: (N, 1) — predicted cell count as a float
    """
    def __init__(self):
        self.e1 = Conv2D(1,  16);  self.r1 = ReLU();  self.p1 = MaxPool2D()
        self.e2 = Conv2D(16, 32);  self.r2 = ReLU();  self.p2 = MaxPool2D()
        self.e3 = Conv2D(32, 64);  self.r3 = ReLU();  self.p3 = MaxPool2D()
        self.e4 = Conv2D(64,128);  self.r4 = ReLU()
        self.gap = GlobalAvgPool()
        self.fc1 = Linear(128, 64); self.r5 = ReLU()
        self.fc2 = Linear(64,  1)
        self.out = ReLUClamp()      # keep output in [0, MAX_CELLS]

        self.layers = [
            self.e1, self.r1, self.p1,
            self.e2, self.r2, self.p2,
            self.e3, self.r3, self.p3,
            self.e4, self.r4,
            self.gap,
            self.fc1, self.r5,
            self.fc2, self.out,
        ]

    def forward(self, x):
        for l in self.layers:
            x = l.forward(x)
        return x   # (N, 1)

    def backward(self, d):
        for l in reversed(self.layers):
            d = l.backward(d)

    def update(self, lr):
        for l in self.layers:
            if hasattr(l, "W"):
                l.W -= lr * l.dW
                l.b -= lr * l.db


# ── Data ───────────────────────────────────────────────────────────────────────

def preprocess_image(path_or_file, size=IMG_SIZE):
    from PIL import Image as PILImage
    img = PILImage.open(path_or_file)

    if img.mode in ("I;16", "I;16B", "I"):
        arr  = np.array(img, dtype=np.float32)
        low  = np.percentile(arr, 1)
        high = np.percentile(arr, 99)
        arr  = np.clip((arr - low) / (high - low + 1e-8), 0, 1)
        img  = PILImage.fromarray((arr * 255).astype(np.uint8), mode="L")
    elif img.mode == "RGBA":
        bg = PILImage.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        img = bg.convert("L")
    elif img.mode == "P":
        img = img.convert("RGBA").convert("L")
    elif img.mode != "L":
        img = img.convert("L")

    img = img.resize((size, size), PILImage.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    return arr.reshape(1, 1, size, size)


def load_dataset(image_dir, csv_path, size=IMG_SIZE):
    """Loads images and count labels from labels.csv."""
    X, Y = [], []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            try:
                x = preprocess_image(os.path.join(image_dir, row["filename"]), size=size)
                y = float(row["count"])
                X.append(x)
                Y.append(y)
            except Exception as e:
                print(f"  Skipping {row.get('filename','?')}: {e}")

    if not X:
        return None, None

    X   = np.concatenate(X, axis=0).astype(np.float32)
    Y   = np.array(Y, dtype=np.float32)
    idx = np.random.permutation(len(X))
    return X[idx], Y[idx]


# ── Save / Load ────────────────────────────────────────────────────────────────

def save_model(model, path=WEIGHTS_FILE):
    weights = {}
    i = 0
    for l in model.layers:
        if hasattr(l, "W"):
            weights[f"W_{i}"] = l.W
            weights[f"b_{i}"] = l.b
            i += 1
    np.savez(path, **weights)
    print(f"Weights saved → {path}")


def load_model(path=WEIGHTS_FILE):
    model = CountCNN()
    if not os.path.exists(path):
        print("No weights file — fresh model.")
        return model
    data = np.load(path)
    i = 0
    for l in model.layers:
        if hasattr(l, "W"):
            try:
                l.W = data[f"W_{i}"]
                l.b = data[f"b_{i}"]
            except KeyError:
                print("Weight mismatch — resetting.")
                return CountCNN()
            i += 1
    print("Weights loaded.")
    return model