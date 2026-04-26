"""
cnn_model.py — Leukocyte Direct Regression CNN
================================================
The CNN directly outputs cell locations, radii, and confidences.
No heatmaps. No peak extraction. No post-processing sliders.
The model IS the detector.

Architecture:
    Encoder (Conv + Pool) → GlobalAvgPool → FC layers → output vector

Output vector per image: MAX_CELLS × 4 values
    [conf, x, y, r]  for each cell slot

    conf  — 0.0 to 1.0, is there a cell in this slot?
    x, y  — normalized position (0.0 = left/top, 1.0 = right/bottom)
    r     — normalized radius (0.0 to 1.0 of image size)

At inference, slots with conf > 0.5 are returned as detections.
x, y, r are converted back to pixel values for display.

Loss:
    For slots that have a real cell → MSE on x, y, r + BCE on conf
    For empty slots               → only BCE on conf (push toward 0)
"""

import numpy as np
import os
import csv

np.random.seed(42)

WEIGHTS_FILE = "model_weights.npz"
IMG_SIZE     = 128
MAX_CELLS    = 6          # must match leukocyte_generator.py
CONF_THRESH  = 0.5        # slots above this are returned as detections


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


class Sigmoid:
    def forward(self, x):
        self.out = 1 / (1 + np.exp(-np.clip(x, -50, 50)))
        return self.out
    def backward(self, d):
        return d * self.out * (1 - self.out)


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
    """Collapses spatial dims — works for any image size."""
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


# ── Model ──────────────────────────────────────────────────────────────────────

OUTPUT_SIZE = MAX_CELLS * 4   # [conf, x, y, r] × MAX_CELLS

class LeukocyteCNN:
    """
    Encoder CNN → direct regression output.

    Input:  (N, 1, H, W) grayscale image
    Output: (N, MAX_CELLS * 4)
            flattened as [conf0, x0, y0, r0,  conf1, x1, y1, r1,  ...]
            all values in [0, 1] — x, y, r are normalized by IMG_SIZE
    """
    def __init__(self):
        # Encoder
        self.e1 = Conv2D(1,  16);  self.r1 = ReLU();  self.p1 = MaxPool2D()
        self.e2 = Conv2D(16, 32);  self.r2 = ReLU();  self.p2 = MaxPool2D()
        self.e3 = Conv2D(32, 64);  self.r3 = ReLU();  self.p3 = MaxPool2D()
        self.e4 = Conv2D(64, 128); self.r4 = ReLU()

        # Global pool + FC regression head
        self.gap = GlobalAvgPool()            # → (N, 128)
        self.fc1 = Linear(128, 256);  self.r5 = ReLU()
        self.fc2 = Linear(256, 128);  self.r6 = ReLU()
        self.fc3 = Linear(128, OUTPUT_SIZE)
        self.sig = Sigmoid()                  # all outputs → [0, 1]

        self.layers = [
            self.e1, self.r1, self.p1,
            self.e2, self.r2, self.p2,
            self.e3, self.r3, self.p3,
            self.e4, self.r4,
            self.gap,
            self.fc1, self.r5,
            self.fc2, self.r6,
            self.fc3, self.sig,
        ]

    def forward(self, x):
        for l in self.layers:
            x = l.forward(x)
        return x.reshape(x.shape[0], -1)   # guarantee (N, OUTPUT_SIZE)

    def backward(self, d):
        for l in reversed(self.layers):
            d = l.backward(d)

    def update(self, lr_schedule):
        """
        lr_schedule can be either:
          - a float  → same lr for everything (backward compatible)
          - a dict   → {"base", "conf", "x", "y", "r"} with separate rates

        The final fc3 layer outputs [conf, x, y, r] * MAX_CELLS interleaved.
        We apply per-output learning rates to those specific weight columns,
        and use "base" lr for all other layers (conv, fc1, fc2).
        """
        if isinstance(lr_schedule, (int, float)):
            # Plain float — apply uniformly everywhere
            for l in self.layers:
                if hasattr(l, "W"):
                    l.W -= lr_schedule * l.dW
                    l.b -= lr_schedule * l.db
            return

        lr_base = lr_schedule.get("base", 0.001)
        lr_conf = lr_schedule.get("conf", lr_base)
        lr_x    = lr_schedule.get("x",    lr_base)
        lr_y    = lr_schedule.get("y",    lr_base)
        lr_r    = lr_schedule.get("r",    lr_base)

        for l in self.layers:
            if not hasattr(l, "W"):
                continue

            if l is self.fc3:
                # fc3.W shape: (128, OUTPUT_SIZE)
                # OUTPUT_SIZE = MAX_CELLS * 4, columns interleaved as [conf,x,y,r, conf,x,y,r,...]
                dW_scaled = np.zeros_like(l.dW)
                db_scaled = np.zeros_like(l.db)
                for slot in range(MAX_CELLS):
                    i = slot * 4
                    dW_scaled[:, i]   = lr_conf * l.dW[:, i]    # conf
                    dW_scaled[:, i+1] = lr_x    * l.dW[:, i+1]  # x
                    dW_scaled[:, i+2] = lr_y    * l.dW[:, i+2]  # y
                    dW_scaled[:, i+3] = lr_r    * l.dW[:, i+3]  # r
                    db_scaled[i]      = lr_conf * l.db[i]
                    db_scaled[i+1]    = lr_x    * l.db[i+1]
                    db_scaled[i+2]    = lr_y    * l.db[i+2]
                    db_scaled[i+3]    = lr_r    * l.db[i+3]
                l.W -= dW_scaled
                l.b -= db_scaled
            else:
                l.W -= lr_base * l.dW
                l.b -= lr_base * l.db


# ── Loss ───────────────────────────────────────────────────────────────────────

def _hungarian_match(pred_xyr, gt_xyr):
    """
    Matches predicted slots to ground truth cells using the Hungarian algorithm.
    This stops the model from averaging positions across all cells.

    pred_xyr: (MAX_CELLS, 3) — predicted [x, y, r] for each slot
    gt_xyr:   (n_cells,   3) — ground truth [x, y, r] for real cells only

    Returns: list of (pred_slot_idx, gt_cell_idx) pairs — optimal assignment.

    How it works:
        Build a cost matrix where cost[i,j] = distance from pred slot i to gt cell j.
        Then find the assignment that minimizes total cost.
        We implement this with a simple greedy approach (good enough for MAX_CELLS <= 6).
    """
    n_pred = len(pred_xyr)
    n_gt   = len(gt_xyr)
    if n_gt == 0:
        return []

    # Cost matrix: squared distance between each pred and each gt
    cost = np.zeros((n_pred, n_gt))
    for i, (px, py, pr) in enumerate(pred_xyr):
        for j, (gx, gy, gr) in enumerate(gt_xyr):
            cost[i, j] = (px-gx)**2 + (py-gy)**2 + (pr-gr)**2

    # Greedy matching — assign closest pairs first
    matched_pred = set()
    matched_gt   = set()
    pairs        = []

    flat_idx = np.argsort(cost.flatten())
    for idx in flat_idx:
        i, j = divmod(int(idx), n_gt)
        if i not in matched_pred and j not in matched_gt:
            pairs.append((i, j))
            matched_pred.add(i)
            matched_gt.add(j)
        if len(pairs) == min(n_pred, n_gt):
            break

    return pairs


def detection_loss(pred, target):
    """
    Loss with Hungarian matching — each predicted slot is matched to the
    nearest ground truth cell BEFORE computing position loss.
    This prevents the model from averaging all cell positions to the center.

    Returns: total loss, gradient, breakdown dict
        breakdown keys: conf, x, y, r — each loss separately
    """
    N    = pred.shape[0]
    grad = np.zeros_like(pred)
    eps  = 1e-7
    lam         = 5.0   # position/size weight
    empty_weight = 3.0  # how hard to penalize false confidence on empty slots
                        # higher = model learns to say "nothing here" more aggressively

    conf_loss = 0.0
    x_loss    = 0.0
    y_loss    = 0.0
    r_loss    = 0.0

    for n in range(N):
        p = pred[n]    # (MAX_CELLS*4,)
        t = target[n]  # (MAX_CELLS*4,)

        # Extract ground truth cells (slots where conf > 0.5)
        gt_cells  = []   # list of (slot_in_target, x, y, r)
        for slot in range(MAX_CELLS):
            i = slot * 4
            if t[i] > 0.5:
                gt_cells.append((slot, t[i+1], t[i+2], t[i+3]))

        # All predicted slots
        pred_xyr = [(p[slot*4+1], p[slot*4+2], p[slot*4+3]) for slot in range(MAX_CELLS)]
        gt_xyr   = [(gx, gy, gr) for _, gx, gy, gr in gt_cells]

        # Hungarian match
        pairs = _hungarian_match(pred_xyr, gt_xyr)
        matched_pred_slots = {pi for pi, _ in pairs}

        for slot in range(MAX_CELLS):
            i      = slot * 4
            p_conf = p[i]
            p_x    = p[i+1]
            p_y    = p[i+2]
            p_r    = p[i+3]

            # Find if this slot was matched to a gt cell
            gt_match = None
            for pi, gi in pairs:
                if pi == slot:
                    _, gx, gy, gr = gt_cells[gi]
                    gt_match = (gx, gy, gr)
                    break

            if gt_match is not None:
                gx, gy, gr = gt_match

                # Confidence: push toward 1
                bce        = -(np.log(p_conf + eps))
                d_conf     = -(1.0 / (p_conf + eps)) * p_conf * (1 - p_conf)
                conf_loss += bce / N
                grad[n, i] += -1.0 / (p_conf + eps) * p_conf * (1-p_conf) / N

                # Position + size
                dx = p_x - gx;  x_loss += dx**2 / N;  grad[n, i+1] += lam * 2*dx / N
                dy = p_y - gy;  y_loss += dy**2 / N;  grad[n, i+2] += lam * 2*dy / N
                dr = p_r - gr;  r_loss += dr**2 / N;  grad[n, i+3] += lam * 2*dr / N

            else:
                # Unmatched slot — push confidence toward 0, weighted more heavily
                bce        = -(np.log(1 - p_conf + eps))
                conf_loss += empty_weight * bce / N
                grad[n, i] += empty_weight * (1.0 / (1 - p_conf + eps)) * p_conf * (1-p_conf) / N

    total = conf_loss + lam * (x_loss + y_loss + r_loss)

    breakdown = {
        "conf": round(float(conf_loss), 5),
        "x":    round(float(x_loss),    5),
        "y":    round(float(y_loss),    5),
        "r":    round(float(r_loss),    5),
    }

    return float(total), grad, breakdown


# ── Inference ──────────────────────────────────────────────────────────────────

def decode_output(raw, img_size=IMG_SIZE, conf_thresh=CONF_THRESH):
    """
    Converts raw model output into a list of cell dicts.
    Only returns slots where conf > conf_thresh.
    """
    cells = []
    raw   = np.array(raw).flatten()
    for slot in range(MAX_CELLS):
        i    = slot * 4
        conf = float(raw[i])
        if conf < conf_thresh:
            continue
        cells.append({
            "x":          int(round(float(raw[i+1]) * img_size)),
            "y":          int(round(float(raw[i+2]) * img_size)),
            "radius":     max(int(round(float(raw[i+3]) * img_size)), 2),
            "confidence": round(conf, 3),
        })
    cells.sort(key=lambda c: -c["confidence"])
    return cells


# ── Data ───────────────────────────────────────────────────────────────────────

def preprocess_image(path_or_file, size=IMG_SIZE):
    from PIL import Image as PILImage
    img = PILImage.open(path_or_file)

    # Handle every possible PIL mode
    if img.mode in ("I;16", "I;16B", "I"):
        # 16-bit grayscale TIF — normalize before anything else
        arr  = np.array(img, dtype=np.float32)
        low  = np.percentile(arr, 1)
        high = np.percentile(arr, 99)
        arr  = np.clip((arr - low) / (high - low + 1e-8), 0, 1)
        img  = PILImage.fromarray((arr * 255).astype(np.uint8), mode="L")
    elif img.mode == "RGBA":
        # PNG with transparency — flatten onto white background first
        bg  = PILImage.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        img = bg.convert("L")
    elif img.mode == "P":
        # Palette mode — convert via RGBA to handle transparent PNGs
        img = img.convert("RGBA").convert("L")
    elif img.mode == "LA":
        img = img.convert("L")
    elif img.mode != "L":
        # RGB, CMYK, or anything else
        img = img.convert("L")

    img = img.resize((size, size), PILImage.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    return arr.reshape(1, 1, size, size)


def build_target_vector(cells_in_image, img_size=IMG_SIZE):
    """
    Converts a list of (x, y, r) cells into the flat (MAX_CELLS*4,) target vector.
    Slots with no cell get [0, 0, 0, 0].
    """
    vec = np.zeros(MAX_CELLS * 4, dtype=np.float32)
    for slot, (cx, cy, r) in enumerate(cells_in_image[:MAX_CELLS]):
        i          = slot * 4
        vec[i]     = 1.0                        # conf
        vec[i+1]   = np.clip(cx / img_size, 0, 1)
        vec[i+2]   = np.clip(cy / img_size, 0, 1)
        vec[i+3]   = np.clip(r  / img_size, 0, 1)
    return vec


def load_dataset(image_dir, csv_path, size=IMG_SIZE):
    """
    Loads images and builds target vectors from labels.csv.
    Returns X (N,1,H,W) and Y (N, MAX_CELLS*4).
    """
    X, Y = [], []
    scale = size / 128.0

    with open(csv_path) as f:
        for row in csv.DictReader(f):
            try:
                x = preprocess_image(os.path.join(image_dir, row["filename"]), size=size)
                cells = []
                for j in range(1, MAX_CELLS + 1):
                    cx = row.get(f"x{j}", "").strip()
                    cy = row.get(f"y{j}", "").strip()
                    r  = row.get(f"r{j}", "").strip()
                    if cx and cy and r:
                        cells.append((float(cx)*scale, float(cy)*scale, float(r)*scale))

                vec = build_target_vector(cells, img_size=size)
                X.append(x)
                Y.append(vec)
            except Exception as e:
                print(f"  Skipping {row.get('filename','?')}: {e}")

    if not X:
        return None, None

    X   = np.concatenate(X, axis=0).astype(np.float32)
    Y   = np.stack(Y, axis=0).astype(np.float32)
    idx = np.random.permutation(len(X))
    return X[idx], Y[idx]



# ── Learning Rate Scheduler ────────────────────────────────────────────────────

class AdaptiveScheduler:
    """
    Automatically adjusts learning rates based on loss behavior:

    - Zigzag detected  (loss oscillates up/down) → decrease lr by decay factor
    - Flat detected    (loss barely moving)       → increase lr by boost factor
    - Smooth decrease  (doing well)               → keep lr the same

    Works independently per component (conf, x, y, r, base).
    """

    def __init__(self, lr_schedule, patience=3, decay=0.5, boost=1.3,
                 min_lr=1e-6, max_lr=0.01):
        """
        lr_schedule : dict with keys base, conf, x, y, r
        patience    : how many epochs of flat/zigzag before adjusting
        decay       : multiply lr by this when zigzagging (e.g. 0.5 = halve)
        boost       : multiply lr by this when flat      (e.g. 1.3 = 30% increase)
        min_lr      : never go below this
        max_lr      : never go above this
        """
        self.lrs      = {k: float(v) for k, v in lr_schedule.items()}
        self.patience = patience
        self.decay    = decay
        self.boost    = boost
        self.min_lr   = min_lr
        self.max_lr   = max_lr

        # History of losses per component
        self.history  = {k: [] for k in self.lrs}
        self.log      = []   # human-readable adjustment log

    def step(self, breakdown):
        """
        Call once per epoch with the breakdown dict from detection_loss.
        breakdown keys: conf, x, y, r
        Also updates "base" based on the average of all components.
        """
        # Map breakdown keys to lr keys
        key_map = {"conf": "conf", "x": "x", "y": "y", "r": "r"}

        for bd_key, lr_key in key_map.items():
            val = breakdown[bd_key]
            self.history[lr_key].append(val)

            if len(self.history[lr_key]) < self.patience + 1:
                continue  # not enough history yet

            recent = self.history[lr_key][-(self.patience+1):]
            action = self._detect(recent)

            old_lr = self.lrs[lr_key]
            if action == "decrease":
                self.lrs[lr_key] = max(self.min_lr, old_lr * self.decay)
                if self.lrs[lr_key] != old_lr:
                    self.log.append(f"  {lr_key}: zigzag → lr {old_lr:.5f} → {self.lrs[lr_key]:.5f}")
            elif action == "increase":
                self.lrs[lr_key] = min(self.max_lr, old_lr * self.boost)
                if self.lrs[lr_key] != old_lr:
                    self.log.append(f"  {lr_key}: flat   → lr {old_lr:.5f} → {self.lrs[lr_key]:.5f}")

        # Base lr tracks average of all components
        avg = sum(self.lrs[k] for k in ["conf","x","y","r"]) / 4
        self.lrs["base"] = float(np.clip(avg, self.min_lr, self.max_lr))

    def _detect(self, values):
        """
        Given a short window of loss values, detect:
          - "decrease" if zigzagging (alternating up/down)
          - "increase" if flat (not changing much)
          - "ok"       if smoothly decreasing
        """
        diffs = [values[i+1] - values[i] for i in range(len(values)-1)]

        # Zigzag: signs alternate (+ - + or - + -)
        signs = [1 if d > 0 else -1 for d in diffs]
        zigzag = all(signs[i] != signs[i+1] for i in range(len(signs)-1))

        # Flat: total change over window is tiny relative to the values
        total_change = abs(values[-1] - values[0])
        flat = total_change < abs(values[0]) * 0.005  # less than 0.5% change

        if zigzag:
            return "decrease"
        elif flat:
            return "increase"
        return "ok"

    def get_lr_schedule(self):
        return dict(self.lrs)

    def pop_log(self):
        """Returns and clears the adjustment log."""
        log = list(self.log)
        self.log.clear()
        return log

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
    model = LeukocyteCNN()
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
                return LeukocyteCNN()
            i += 1
    print("Weights loaded.")
    return model