"""
detector.py — DAPI Leukocyte Detector
=======================================
Detects and outlines leukocyte nuclei in DAPI-stained TIF images.
Supports single images and multi-frame TIF stacks.
Built from scratch using only NumPy and Pillow.

Pipeline per frame:
    1. Gaussian blur to smooth noise
    2. Otsu thresholding to separate nuclei from background
    3. Distance transform to find cell centers
    4. Watershed to separate overlapping cells
    5. Contour tracing to draw outlines

Usage:
    from detector import get_frame_count, load_frame, detect_frame
"""

import numpy as np
from PIL import Image, ImageDraw


# ── TIF stack helpers ──────────────────────────────────────────────────────────

def get_frame_count(path_or_file):
    """
    Returns total number of frames in a TIF stack.
    Returns 1 for regular single images.
    """
    try:
        img   = Image.open(path_or_file)
        count = 0
        while True:
            count += 1
            img.seek(img.tell() + 1)
    except EOFError:
        pass
    return count


def load_frame(path_or_file, frame=0):
    """
    Loads a single frame from a TIF stack as a normalized float32 array [0,1].
    Handles 8-bit, 16-bit, and RGB TIF files.
    """
    img = Image.open(path_or_file)
    try:
        img.seek(frame)
    except EOFError:
        img.seek(0)

    if img.mode in ("I;16", "I"):
        # 16-bit TIF — use percentile stretch instead of min/max
        # Min/max fails when most pixels are dark with a few bright nuclei
        # (e.g. min=578, max=65535, mean=4319 — min/max makes everything near 0)
        arr  = np.array(img, dtype=np.float32)
        low  = np.percentile(arr, 1)    # ignore darkest 1%
        high = np.percentile(arr, 99)   # ignore brightest 1%
        arr  = np.clip((arr - low) / (high - low + 1e-8), 0, 1)
        return arr.astype(np.float32)
    else:
        arr = np.array(img.convert("L"), dtype=np.float32)
        return arr / 255.0


def frame_to_pil(arr):
    """Convert a normalized float32 frame array to an 8-bit RGB PIL image."""
    return Image.fromarray((arr * 255).astype(np.uint8), mode="L").convert("RGB")


# ── Gaussian blur ──────────────────────────────────────────────────────────────

def gaussian_kernel(size, sigma):
    ax     = np.arange(-(size // 2), size // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    k      = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return k / k.sum()


def convolve2d(image, kernel):
    kh, kw   = kernel.shape
    ph, pw   = kh // 2, kw // 2
    padded   = np.pad(image, ((ph, ph), (pw, pw)), mode="reflect")
    out      = np.zeros_like(image)
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            out[i, j] = (padded[i:i+kh, j:j+kw] * kernel).sum()
    return out


def gaussian_blur(image, sigma=2.0):
    size   = int(6 * sigma) | 1
    kernel = gaussian_kernel(size, sigma)
    return convolve2d(image, kernel)

# ── Richardson-Lucy Deconvolution ──────────────────────────────────────────────

def richardson_lucy(image, psf, iterations=10):
    """
    Richardson-Lucy deconvolution — sharpens blurry microscopy images.

    How it works:
    The microscope blurs the "true" image by convolving it with a Point Spread
    Function (PSF) — basically the shape of how the microscope smears a single
    point of light. RL iteratively estimates the true image by asking:
    "what original image, when blurred by the PSF, would produce what we see?"

    Each iteration:
        estimate = estimate * (observed / (estimate convolved with PSF)) convolved with flipped PSF

    Args:
        image:      normalized float32 image [0, 1]
        psf:        point spread function kernel (gaussian by default)
        iterations: more = sharper but more noise amplification (10-30 is typical)

    Returns:
        deblurred float32 image [0, 1]
    """
    psf_flip = psf[::-1, ::-1]  # flipped PSF for the "adjoint" step
    estimate = image.copy()
    estimate = np.clip(estimate, 1e-6, 1.0)  # avoid division by zero

    for _ in range(iterations):
        # Forward: blur the current estimate
        blurred_estimate = convolve2d(estimate, psf)
        blurred_estimate = np.clip(blurred_estimate, 1e-6, 1.0)

        # Ratio: where did we over/under-estimate?
        ratio = image / blurred_estimate

        # Backward: convolve ratio with flipped PSF and multiply
        estimate = estimate * convolve2d(ratio, psf_flip)
        estimate = np.clip(estimate, 0, 1)

    return estimate.astype(np.float32)


def deblur(image, psf_sigma=2.0, iterations=15):
    """
    Deblur a DAPI microscopy image using Richardson-Lucy deconvolution.

    psf_sigma:  size of the blur kernel to remove. Higher = remove more blur.
                For motion blur, this controls how spread out the PSF is.
    iterations: how many RL steps to run. More = sharper, but noisy if too high.
    """
    # Build a Gaussian PSF — works well for both optical and mild motion blur
    size = int(6 * psf_sigma) | 1
    psf  = gaussian_kernel(size, psf_sigma)
    return richardson_lucy(image, psf, iterations=iterations)



# ── Otsu thresholding ──────────────────────────────────────────────────────────

def otsu_threshold(image):
    # For DAPI images most pixels are background (dark)
    # so we only look at pixels above the 50th percentile
    # to find the threshold between dim background and bright nuclei
    hist, _  = np.histogram(image.flatten(), bins=256, range=(0, 1))
    hist     = hist.astype(np.float64)
    total    = hist.sum()
    sum_tot  = np.sum(np.arange(256) * hist)
    best_t, best_var, sum_bg, w_bg = 0, 0, 0.0, 0.0

    for t in range(256):
        w_bg   += hist[t]
        w_fg    = total - w_bg
        if w_bg == 0 or w_fg == 0:
            continue
        sum_bg += t * hist[t]
        mb      = sum_bg / w_bg
        mf      = (sum_tot - sum_bg) / w_fg
        var     = w_bg * w_fg * (mb - mf) ** 2
        if var > best_var:
            best_var, best_t = var, t

    # For DAPI specifically, the auto threshold tends to be too low
    # so we nudge it up slightly toward the bright end
    return max(best_t / 255.0, np.percentile(image, 85) * 0.7)


# ── Morphological ops ──────────────────────────────────────────────────────────

def _shift_or(mask, dr, dc):
    return np.roll(np.roll(mask, dr, axis=0), dc, axis=1)

def dilate(mask, r=1):
    out = mask.copy()
    for _ in range(r):
        out = out | _shift_or(out,1,0) | _shift_or(out,-1,0) | _shift_or(out,0,1) | _shift_or(out,0,-1)
    return out

def erode(mask, r=1):
    out = mask.copy()
    for _ in range(r):
        out = out & _shift_or(out,1,0) & _shift_or(out,-1,0) & _shift_or(out,0,1) & _shift_or(out,0,-1)
    return out

def open_mask(mask, r=2):  return dilate(erode(mask, r), r)
def close_mask(mask, r=2): return erode(dilate(mask, r), r)


# ── Distance transform ─────────────────────────────────────────────────────────

def distance_transform(mask):
    dist = mask.astype(np.float32)
    for _ in range(max(mask.shape)):
        new = dist.copy()
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            new = np.maximum(new, np.roll(np.roll(dist, dr, 0), dc, 1) * mask)
        if np.allclose(new, dist):
            break
        dist = new
    return dist


# ── Local maxima ───────────────────────────────────────────────────────────────

def find_local_maxima(dist, min_distance=10):
    maxima = []
    H, W   = dist.shape
    md     = min_distance
    for r in range(md, H - md):
        for c in range(md, W - md):
            patch = dist[r-md:r+md+1, c-md:c+md+1]
            if dist[r, c] == patch.max() and dist[r, c] > 0:
                maxima.append((r, c))
    return maxima


# ── Watershed ─────────────────────────────────────────────────────────────────

def watershed(mask, dist, maxima, min_size=50):
    from collections import deque
    labels = np.zeros_like(mask, dtype=np.int32)

    for idx, (r, c) in enumerate(maxima, 1):
        if mask[r, c]:
            labels[r, c] = idx

    queue = deque([(r, c, i+1) for i, (r, c) in enumerate(maxima)])
    neighbors = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]

    while queue:
        r, c, label = queue.popleft()
        for dr, dc in neighbors:
            nr, nc = r+dr, c+dc
            if 0 <= nr < mask.shape[0] and 0 <= nc < mask.shape[1]:
                if mask[nr, nc] and labels[nr, nc] == 0:
                    labels[nr, nc] = label
                    queue.append((nr, nc, label))

    # Filter tiny regions
    final, new_idx = np.zeros_like(labels), 1
    for label in range(1, len(maxima) + 1):
        region = labels == label
        if region.sum() >= min_size:
            final[region] = new_idx
            new_idx += 1

    return final, new_idx - 1


# ── Contour ────────────────────────────────────────────────────────────────────

def get_contour(mask):
    contour = np.zeros_like(mask, dtype=bool)
    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
        contour |= (mask & ~np.roll(np.roll(mask, dr, 0), dc, 1))
    return contour


# ── Main detection function ────────────────────────────────────────────────────

def detect_frame(arr, sigma=2.0, min_cell_size=50, min_distance=10, threshold_adjust=0.0, deblur_strength=2.0, deblur_iterations=15, do_deblur=True):
    """
    Run the full detection pipeline on a single frame array (float32, [0,1]).

    Returns:
        count:     number of cells detected
        outlines:  PIL RGB image with colored outlines + cell number labels
        label_map: numpy int array, each cell has a unique integer id
        original:  PIL RGB image of the raw frame
    """
    # Step 0: Deblur (optional)
    working = deblur(arr, psf_sigma=deblur_strength, iterations=deblur_iterations) if do_deblur else arr

    # Step 1: Smooth remaining noise
    blurred = gaussian_blur(working, sigma=sigma)
    thresh  = otsu_threshold(blurred) + threshold_adjust
    binary  = blurred > thresh
    binary  = open_mask(binary, r=2)
    binary  = close_mask(binary, r=3)

    dist    = distance_transform(binary)
    maxima  = find_local_maxima(dist, min_distance=min_distance)

    orig_rgb = frame_to_pil(arr)

    if not maxima:
        return {"count": 0, "outlines": orig_rgb, "label_map": np.zeros_like(binary, dtype=np.int32), "original": orig_rgb}

    label_map, count = watershed(binary, dist, maxima, min_size=min_cell_size)

    # Draw colored outlines
    orig_8bit = (arr * 255).astype(np.uint8)
    rgb       = np.stack([orig_8bit] * 3, axis=-1)

    np.random.seed(0)
    colors = [(np.random.randint(80,255), np.random.randint(80,255), np.random.randint(80,255))
              for _ in range(count + 1)]

    outlines_img = Image.fromarray(rgb.astype(np.uint8), "RGB")
    draw = ImageDraw.Draw(outlines_img)

    for cell_id in range(1, count + 1):
        rows, cols = np.where(label_map == cell_id)

        if len(rows) == 0:
            continue

        # center
        cy = int(rows.mean())
        cx = int(cols.mean())

        # radius (better version)
        radius = int(np.max(np.sqrt((rows - cy)**2 + (cols - cx)**2)))

        # make sure it's visible
        radius = max(radius, 5)

        color = colors[cell_id]

        # draw circle
        draw.ellipse(
            (cx - radius, cy - radius, cx + radius, cy + radius),
            outline=color,
            width=2
        )

        # label
        draw.text((cx - 4, cy - 6), str(cell_id), fill=(255, 255, 80))

    return {
        "count":     count,
        "outlines":  outlines_img,
        "label_map": label_map,
        "original":  orig_rgb,
    }