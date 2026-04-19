"""
app.py — Leukocyte Analyzer UI
================================
Run with:
    pip install streamlit Pillow numpy
    streamlit run app.py
"""

import streamlit as st
import numpy as np
from PIL import Image, ImageDraw
import os, sys, io
import time  # make sure this is at top of file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lukocyte_detection import get_frame_count, load_frame, frame_to_pil, detect_frame
from CNN_model_test import (
    LeukocyteCNN,
    load_dataset,
    save_model,
    load_model,
    preprocess_image,
    heatmap_loss,
    extract_peaks,
    WEIGHTS_FILE,
    IMG_SIZE,
)

# ── Page config ─────────────────────────────────────────────────────────────────

st.set_page_config(page_title="Leukocyte Analyzer", page_icon="🔬", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=DM+Sans:wght@300;400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.main { background: #080c10; }
.block-container { padding: 2rem 2.5rem; max-width: 1400px; }
h1 { font-size: 2.2rem !important; font-weight: 700 !important; color: #e8f4f8; }
h2 { font-size: 1.3rem !important; font-weight: 600 !important; color: #c8dde8; }
h3 { font-size: 1rem !important; font-weight: 600 !important; color: #a0bcc8; }
p  { color: #8099a8; }
.stat-card { background:#0d1318; border:1px solid #1a2530; border-radius:10px; padding:1rem 1.4rem; text-align:center; }
.stat-val  { font-size:1.8rem; font-weight:700; color:#4fc3f7; font-family:'JetBrains Mono',monospace; }
.stat-lbl  { font-size:0.72rem; color:#4a6070; text-transform:uppercase; letter-spacing:1.2px; margin-top:3px; }
.log-box   { background:#060a0d; border:1px solid #1a2530; border-radius:8px; padding:1rem;
             font-family:'JetBrains Mono',monospace; font-size:0.8rem; color:#4fc3f7;
             max-height:300px; overflow-y:auto; white-space:pre; }
.cell-card { background:#0d1318; border:1px solid #1a2530; border-radius:8px; padding:0.7rem 1rem; margin-bottom:0.5rem; }
.stButton > button { background:#0e3a5c; color:#4fc3f7; border:1px solid #1a5a8c;
                     border-radius:8px; font-weight:600; width:100%; transition:all 0.2s; }
.stButton > button:hover { background:#1a5a8c; }
.stTabs [data-baseweb="tab"] { font-weight:600; color:#4a6070; }
.stTabs [aria-selected="true"] { color:#4fc3f7 !important; border-bottom-color:#4fc3f7 !important; }
.stProgress > div > div { background:#4fc3f7; }
</style>
""", unsafe_allow_html=True)


# ── Session state ───────────────────────────────────────────────────────────────

for key, default in [
    ("model", None),
    ("trained_epochs", 0),
    ("last_val_loss", None),
    ("last_count", None),
    ("train_log", []),
]:
    if key not in st.session_state:
        st.session_state[key] = default

    if "detect_params" not in st.session_state:
        st.session_state.detect_params = {
            "threshold": 0.5,
            "min_dist": 10
        }


def get_model():
    if st.session_state.model is None:
        if os.path.exists(WEIGHTS_FILE):
            st.session_state.model = load_model()
        else:
            st.session_state.model = LeukocyteCNN()
    return st.session_state.model


# ── Header ──────────────────────────────────────────────────────────────────────

st.markdown("# 🔬 Leukocyte Analyzer")
st.markdown("<p style='color:#4a6070;margin-top:-0.8rem;margin-bottom:1.5rem;'>Heatmap CNN — finds count, location, size, and confidence for every detected cell</p>", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
with c1:
    has_w = os.path.exists(WEIGHTS_FILE)
    st.markdown(f"""<div class='stat-card'><div class='stat-val' style='color:{"#4ade80" if has_w else "#f87171"};font-size:1rem;'>{"● Trained" if has_w else "○ Untrained"}</div><div class='stat-lbl'>CNN Status</div></div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""<div class='stat-card'><div class='stat-val'>{st.session_state.trained_epochs}</div><div class='stat-lbl'>Epochs trained</div></div>""", unsafe_allow_html=True)
with c3:
    loss_s = f"{st.session_state.last_val_loss:.4f}" if st.session_state.last_val_loss else "—"
    st.markdown(f"""<div class='stat-card'><div class='stat-val'>{loss_s}</div><div class='stat-lbl'>Last val loss</div></div>""", unsafe_allow_html=True)
with c4:
    cnt_s = str(st.session_state.last_count) if st.session_state.last_count is not None else "—"
    st.markdown(f"""<div class='stat-card'><div class='stat-val'>{cnt_s}</div><div class='stat-lbl'>Last cell count</div></div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

tab_analyze, tab_train, tab_detect = st.tabs([
    "🧬 Analyze Image", "🏋️ Train CNN", "🔍 Detect (classical)"
])


# ══════════════════════════════════════════════════════════════════════════════
# 🧬 ANALYZE TAB — CNN heatmap + circles + info
# ══════════════════════════════════════════════════════════════════════════════
with tab_analyze:
    st.markdown("## Analyze Image")
    st.markdown(
        "<p>CNN outputs a heatmap showing cell probability density. No post-processing detection is used.</p>",
        unsafe_allow_html=True
    )

    file = st.file_uploader(
        "Upload image",
        type=["tif", "tiff", "png", "jpg", "jpeg"],
        key="analyze_upload"
    )

    if file:
        model = get_model()

        with st.spinner("Running CNN..."):
            x = preprocess_image(file, size=IMG_SIZE)
            heatmap = model.forward(x)[0, 0]

        # ── ORIGINAL IMAGE ──
        orig_img = Image.open(file).convert("RGB").resize((IMG_SIZE, IMG_SIZE))

        # ── HEATMAP VISUALIZATION ──
        hm_norm = (heatmap * 255).astype(np.uint8)

        # color map (pure visualization, NOT detection)
        hm_color = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        hm_color[:, :, 0] = hm_norm
        hm_color[:, :, 2] = 255 - hm_norm

        hm_img = Image.fromarray(hm_color, "RGB")

        # blend overlay
        blend_arr = (np.array(orig_img) * 0.6 + np.array(hm_img) * 0.4).astype(np.uint8)
        blend_img = Image.fromarray(blend_arr, "RGB")

        # ── "CNN OUTPUT STATS" (NOT DETECTION) ──
        intensity = float(np.mean(heatmap))
        peak_intensity = float(np.max(heatmap))

        st.markdown("## 🧠 CNN Output")

        c1, c2, c3 = st.columns(3)
        c1.metric("Mean activation", f"{intensity:.4f}")
        c2.metric("Peak activation", f"{peak_intensity:.4f}")
        c3.metric("Max response area", f"{np.sum(heatmap > 0.5)} px")

        # ── DISPLAY ──
        col1, col2, col3 = st.columns(3)

        with col1:
            st.image(orig_img, caption="Original", use_column_width=True)

        with col2:
            st.image(hm_img, caption="CNN Heatmap (raw output)", use_column_width=True)

        with col3:
            st.image(blend_img, caption="Overlay (interpretation only)", use_column_width=True)

    else:
        st.markdown(
            "<p style='color:gray'>Upload an image to see CNN heatmap output</p>",
            unsafe_allow_html=True
        )

# ══════════════════════════════════════════════════════════════════════════════
# 🔍 DETECT TAB — classical watershed (kept but not primary)
# ══════════════════════════════════════════════════════════════════════════════

with tab_detect:
    st.markdown("## Classical Detector")
    st.markdown("<p>Watershed-based detector — kept for reference. Use the CNN Analyze tab for primary results.</p>", unsafe_allow_html=True)
    st.markdown("")

    uploaded = st.file_uploader("Upload TIF or image",
                                type=["tif","tiff","png","jpg","jpeg"],
                                key="detect_upload")

    if uploaded:
        frame_count = get_frame_count(uploaded)
        st.write(f"{frame_count} frame(s) detected")
        if frame_count > 1:
            frame_idx = st.slider("Frame", 0, frame_count - 1, 0)
        else:
            frame_idx = 0
            st.caption("Only 1 frame detected")
        arr = load_frame(uploaded, frame=frame_idx)
        st.image(frame_to_pil(arr), caption="Raw frame")

        if st.button("Run Detection"):
            result = detect_frame(arr)
            st.image(result["outlines"], caption=f"Detected: {result['count']} cells")
            st.session_state.last_count = result["count"]