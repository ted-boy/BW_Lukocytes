"""
app.py — CNN Trainer & Predictor UI
=====================================
Streamlit interface for training and testing the CNN from scratch.

Run with:
    pip install streamlit Pillow
    streamlit run app.py
"""

import streamlit as st
import numpy as np
from PIL import Image
import io
import sys
import os

# Make sure cnn_from_scratch.py is importable from the same folder
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from CNN_model_test import (
    SimpleCNN, make_dataset, batch_iter,
    cross_entropy_loss, softmax, accuracy,
    save_model, load_model, WEIGHTS_FILE
)

# ── Page config ────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="CNN Trainer",
    page_icon="🧠",
    layout="wide"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Syne', sans-serif;
    }
    code, pre, .stCode {
        font-family: 'JetBrains Mono', monospace !important;
    }
    .main { background-color: #0a0a0f; }
    .block-container { padding: 2rem 3rem; }

    h1 { font-size: 2.8rem !important; font-weight: 800 !important; letter-spacing: -1px; }
    h2 { font-size: 1.4rem !important; font-weight: 700 !important; letter-spacing: -0.5px; }
    h3 { font-size: 1.1rem !important; font-weight: 600 !important; }

    .stat-box {
        background: #13131a;
        border: 1px solid #2a2a3a;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
    }
    .stat-value {
        font-size: 2rem;
        font-weight: 800;
        color: #7df9aa;
        font-family: 'JetBrains Mono', monospace;
    }
    .stat-label {
        font-size: 0.75rem;
        color: #666;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 4px;
    }
    .pred-bright {
        background: linear-gradient(135deg, #1a2a1a, #0d1f0d);
        border: 1px solid #3a7a3a;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
    }
    .pred-dark {
        background: linear-gradient(135deg, #1a1a2a, #0d0d1f);
        border: 1px solid #3a3a7a;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
    }
    .pred-label {
        font-size: 2.5rem;
        font-weight: 800;
    }
    .pred-conf {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1rem;
        color: #aaa;
        margin-top: 0.3rem;
    }
    .log-box {
        background: #0d0d12;
        border: 1px solid #1e1e2e;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.82rem;
        color: #7df9aa;
        max-height: 300px;
        overflow-y: auto;
    }
    .stButton > button {
        background: #7df9aa;
        color: #0a0a0f;
        font-weight: 700;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 1.5rem;
        font-family: 'Syne', sans-serif;
        font-size: 0.95rem;
        width: 100%;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.85; }
    .stButton > button[kind="secondary"] {
        background: #1e1e2e;
        color: #7df9aa;
        border: 1px solid #2a2a3a;
    }
    div[data-testid="stSlider"] label { color: #aaa; font-size: 0.85rem; }
    .stFileUploader { background: #13131a; border-radius: 12px; }
    .stProgress > div > div { background: #7df9aa; }
    .stTabs [data-baseweb="tab"] { font-family: 'Syne', sans-serif; font-weight: 600; }
    .stTabs [aria-selected="true"] { color: #7df9aa !important; }
    section[data-testid="stSidebar"] { background: #0d0d12; border-right: 1px solid #1e1e2e; }
</style>
""", unsafe_allow_html=True)


# ── Session state ──────────────────────────────────────────────────────────────

if "model" not in st.session_state:
    st.session_state.model = None
if "train_log" not in st.session_state:
    st.session_state.train_log = []
if "trained_epochs" not in st.session_state:
    st.session_state.trained_epochs = 0
if "last_acc" not in st.session_state:
    st.session_state.last_acc = None


# ── Helpers ────────────────────────────────────────────────────────────────────

def preprocess_image(uploaded_file):
    """
    Takes an uploaded image file, converts to 8x8 grayscale numpy array
    in the shape the CNN expects: (1, 1, 8, 8)
    """
    img = Image.open(uploaded_file).convert("L")  # grayscale
    img = img.resize((8, 8), Image.LANCZOS)        # resize to 8x8
    arr = np.array(img, dtype=np.float32) / 255.0  # normalize 0-1
    return arr.reshape(1, 1, 8, 8)                 # add batch + channel dims

def get_model():
    """Returns current model, loading from disk if needed."""
    if st.session_state.model is None:
        if os.path.exists(WEIGHTS_FILE):
            st.session_state.model = load_model()
        else:
            st.session_state.model = SimpleCNN()
    return st.session_state.model

def run_training(epochs, lr, n_train, n_test):
    """Runs training and streams log lines into session state."""
    model = get_model()
    X_train, y_train = make_dataset(n_train)
    X_test,  y_test  = make_dataset(n_test)

    log = st.session_state.train_log
    log.append(f"Starting training: {epochs} epochs, lr={lr}, {n_train} samples")
    log.append(f"{'Epoch':>5}  {'Loss':>8}  {'Train':>7}  {'Test':>7}")
    log.append("─" * 35)

    progress = st.progress(0)
    status   = st.empty()

    for epoch in range(1, epochs + 1):
        epoch_loss = 0
        for xb, yb in batch_iter(X_train, y_train):
            logits     = model.forward(xb)
            loss, dout = cross_entropy_loss(logits, yb)
            epoch_loss += loss
            model.backward(dout)
            model.update(lr)

        progress.progress(epoch / epochs)
        status.markdown(f"**Epoch {epoch}/{epochs}**")

        if epoch % max(1, epochs // 10) == 0 or epoch == 1 or epoch == epochs:
            tr_acc = accuracy(model, X_train, y_train)
            te_acc = accuracy(model, X_test,  y_test)
            log.append(f"{epoch:>5}  {epoch_loss:>8.4f}  {tr_acc:>6.1%}  {te_acc:>6.1%}")

    final_acc = accuracy(model, X_test, y_test)
    log.append(f"\n✓ Done. Final test accuracy: {final_acc:.1%}")

    st.session_state.model         = model
    st.session_state.trained_epochs += epochs
    st.session_state.last_acc       = final_acc

    save_model(model)
    progress.empty()
    status.empty()
    return final_acc


# ── Header ─────────────────────────────────────────────────────────────────────

st.markdown("# 🧠 CNN Trainer")
st.markdown("<p style='color:#666; margin-top:-1rem; margin-bottom:2rem;'>Train and test your convolutional neural network</p>", unsafe_allow_html=True)

# Model status bar
col1, col2, col3 = st.columns(3)
with col1:
    weights_exist = os.path.exists(WEIGHTS_FILE)
    status_color  = "#7df9aa" if weights_exist else "#ff6b6b"
    status_text   = "Weights loaded" if weights_exist else "No weights"
    st.markdown(f"""<div class='stat-box'>
        <div class='stat-value' style='color:{status_color}; font-size:1rem;'>{"●" if weights_exist else "○"} {status_text}</div>
        <div class='stat-label'>Model Status</div>
    </div>""", unsafe_allow_html=True)

with col2:
    st.markdown(f"""<div class='stat-box'>
        <div class='stat-value'>{st.session_state.trained_epochs}</div>
        <div class='stat-label'>Epochs this session</div>
    </div>""", unsafe_allow_html=True)

with col3:
    acc_display = f"{st.session_state.last_acc:.1%}" if st.session_state.last_acc else "—"
    st.markdown(f"""<div class='stat-box'>
        <div class='stat-value'>{acc_display}</div>
        <div class='stat-label'>Last test accuracy</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ── Tabs ───────────────────────────────────────────────────────────────────────

tab_train, tab_predict, tab_weights = st.tabs(["🏋️ Train", "🔍 Predict", "💾 Weights"])


# ── Train tab ──────────────────────────────────────────────────────────────────

with tab_train:
    st.markdown("## Training Settings")
    st.markdown("<p style='color:#666;'>Configure and run a training cycle. Existing weights are loaded and continued — not reset.</p>", unsafe_allow_html=True)
    st.markdown("")

    c1, c2 = st.columns(2)
    with c1:
        epochs  = st.slider("Epochs", 1, 200, 20)
        lr      = st.select_slider("Learning Rate", options=[0.0001, 0.001, 0.005, 0.01, 0.05, 0.1], value=0.001)
    with c2:
        n_train = st.slider("Training samples", 100, 20000, 5000, step=100)
        n_test  = st.slider("Test samples", 50, 5000, 1000, step=50)

    st.markdown("")
    col_run, col_reset = st.columns([3, 1])
    with col_run:
        if st.button("▶ Start Training", key="train_btn"):
            with st.spinner("Training..."):
                final_acc = run_training(epochs, lr, n_train, n_test)
            st.success(f"Training complete! Final accuracy: {final_acc:.1%}")
            st.rerun()

    with col_reset:
        if st.button("Reset weights", key="reset_btn"):
            if os.path.exists(WEIGHTS_FILE):
                os.remove(WEIGHTS_FILE)
            st.session_state.model         = SimpleCNN()
            st.session_state.train_log     = []
            st.session_state.trained_epochs = 0
            st.session_state.last_acc       = None
            st.success("Weights reset.")
            st.rerun()

    # Training log
    if st.session_state.train_log:
        st.markdown("### Training Log")
        log_text = "\n".join(st.session_state.train_log)
        st.markdown(f"<div class='log-box'><pre>{log_text}</pre></div>", unsafe_allow_html=True)


# ── Predict tab ────────────────────────────────────────────────────────────────

with tab_predict:
    st.markdown("## Predict")
    st.markdown("<p style='color:#666;'>Upload an image and the model will classify it as bright or dark.</p>", unsafe_allow_html=True)
    st.markdown("")

    p1, p2 = st.columns([1, 1])

    with p1:
        uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])

        if uploaded:
            img = Image.open(uploaded)
            st.image(img, caption="Uploaded image", use_column_width=True)

    with p2:
        if uploaded:
            model = get_model()
            x     = preprocess_image(uploaded)

            logits = model.forward(x)
            probs  = softmax(logits)[0]
            pred   = int(np.argmax(probs))
            conf   = float(probs[pred])

            names     = ["Dark", "Bright"]
            colors    = ["pred-dark", "pred-bright"]
            emojis    = ["🌑", "☀️"]
            bar_color = ["#6b6bff", "#7df9aa"]

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(f"""<div class='{colors[pred]}'>
                <div class='pred-label'>{emojis[pred]} {names[pred]}</div>
                <div class='pred-conf'>{conf:.1%} confidence</div>
            </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("**Class probabilities**")
            for i, (name, prob) in enumerate(zip(names, probs)):
                st.markdown(f"<small style='color:#aaa;'>{name}</small>", unsafe_allow_html=True)
                st.progress(float(prob))
                st.markdown(f"<small style='color:#666; font-family:monospace;'>{prob:.1%}</small>", unsafe_allow_html=True)

            # Show what the model actually sees (8x8 resized)
            st.markdown("<br>**What the model sees (8×8)**", unsafe_allow_html=True)
            small = Image.open(uploaded).convert("L").resize((8, 8), Image.LANCZOS)
            small_big = small.resize((128, 128), Image.NEAREST)  # pixelated zoom
            st.image(small_big, caption="8×8 input to CNN", width=128)

        else:
            st.markdown("<br><br>", unsafe_allow_html=True)
            st.markdown("<p style='color:#444; text-align:center;'>Upload an image to see predictions</p>", unsafe_allow_html=True)


# ── Weights tab ────────────────────────────────────────────────────────────────

with tab_weights:
    st.markdown("## Weights")
    st.markdown("")

    if os.path.exists(WEIGHTS_FILE):
        st.success(f"Weights file found: `{WEIGHTS_FILE}`")

        # Show weight stats
        data = np.load(WEIGHTS_FILE)
        st.markdown("### Layer summary")
        rows = []
        for key in data.files:
            arr = data[key]
            rows.append({"Layer": key, "Shape": str(arr.shape),
                         "Mean": f"{arr.mean():.4f}", "Std": f"{arr.std():.4f}"})

        st.table(rows)

        # Download button
        with open(WEIGHTS_FILE, "rb") as f:
            st.download_button(
                label="⬇ Download weights",
                data=f,
                file_name="model_weights.npz",
                mime="application/octet-stream"
            )
    else:
        st.warning("No weights file found. Train the model first.")

    st.markdown("---")
    st.markdown("### Upload weights")
    uploaded_weights = st.file_uploader("Upload a model_weights.npz file", type=["npz"])
    if uploaded_weights:
        with open(WEIGHTS_FILE, "wb") as f:
            f.write(uploaded_weights.read())
        st.session_state.model = None  # force reload
        st.success("Weights uploaded and loaded.")
        st.rerun()