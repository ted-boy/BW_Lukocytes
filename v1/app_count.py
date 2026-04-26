"""
app_count.py — Leukocyte Counter UI
======================================
Run:
    pip install streamlit Pillow numpy
    streamlit run app_count.py
"""

import streamlit as st
import numpy as np
from PIL import Image
import os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from CNN_Count import (
    CountCNN, load_dataset, save_model, load_model,
    preprocess_image, count_loss,
    WEIGHTS_FILE, IMG_SIZE,
)

# ── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(page_title="Leukocyte Counter", page_icon="🔬", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=DM+Sans:wght@300;400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.main { background: #080c10; }
.block-container { padding: 2rem 2.5rem; max-width: 1200px; }
h1 { font-size:2.2rem !important; font-weight:700 !important; color:#e8f4f8; }
h2 { font-size:1.3rem !important; font-weight:600 !important; color:#c8dde8; }
h3 { font-size:1rem  !important; font-weight:600 !important; color:#a0bcc8; }
p  { color:#8099a8; }
.stat-card { background:#0d1318; border:1px solid #1a2530; border-radius:10px; padding:1rem 1.4rem; text-align:center; }
.stat-val  { font-size:1.8rem; font-weight:700; color:#4fc3f7; font-family:'JetBrains Mono',monospace; }
.stat-lbl  { font-size:0.72rem; color:#4a6070; text-transform:uppercase; letter-spacing:1.2px; margin-top:3px; }
.count-big { font-size:5rem; font-weight:800; color:#4ade80; font-family:'JetBrains Mono',monospace; text-align:center; line-height:1; }
.log-box   { background:#060a0d; border:1px solid #1a2530; border-radius:8px; padding:1rem;
             font-family:'JetBrains Mono',monospace; font-size:0.8rem; color:#4fc3f7;
             max-height:320px; overflow-y:auto; white-space:pre; }
.stButton > button { background:#0e3a5c; color:#4fc3f7; border:1px solid #1a5a8c;
                     border-radius:8px; font-weight:600; width:100%; }
.stButton > button:hover { background:#1a5a8c; }
.stTabs [data-baseweb="tab"] { font-weight:600; color:#4a6070; }
.stTabs [aria-selected="true"] { color:#4fc3f7 !important; border-bottom-color:#4fc3f7 !important; }
.stProgress > div > div { background:#4fc3f7; }
</style>
""", unsafe_allow_html=True)

# ── Session state ────────────────────────────────────────────────────────────

for key, val in [
    ("model", None), ("trained_epochs", 0),
    ("last_val_loss", None), ("last_count", None),
    ("train_log", []), ("loss_history", []),
]:
    if key not in st.session_state:
        st.session_state[key] = val


def get_model():
    if st.session_state.model is None:
        st.session_state.model = load_model() if os.path.exists(WEIGHTS_FILE) else CountCNN()
    return st.session_state.model


# ── Header ───────────────────────────────────────────────────────────────────

st.markdown("# 🔬 Leukocyte Counter")
st.markdown("<p style='color:#4a6070;margin-top:-0.8rem;margin-bottom:1.5rem;'>Simple CNN — just counts leukocytes, no position tracking</p>", unsafe_allow_html=True)

hc1, hc2, hc3 = st.columns(3)
with hc1:
    has_w = os.path.exists(WEIGHTS_FILE)
    st.markdown(f"<div class='stat-card'><div class='stat-val' style='color:{'#4ade80' if has_w else '#f87171'};font-size:1rem;'>{'● Trained' if has_w else '○ Untrained'}</div><div class='stat-lbl'>CNN Status</div></div>", unsafe_allow_html=True)
with hc2:
    st.markdown(f"<div class='stat-card'><div class='stat-val'>{st.session_state.trained_epochs}</div><div class='stat-lbl'>Epochs trained</div></div>", unsafe_allow_html=True)
with hc3:
    ls = f"{st.session_state.last_val_loss:.4f}" if st.session_state.last_val_loss else "—"
    st.markdown(f"<div class='stat-card'><div class='stat-val'>{ls}</div><div class='stat-lbl'>Last val loss</div></div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
tab_count, tab_train = st.tabs(["🔢 Count", "🏋️ Train"])


# ════════════════════════════════════════════════════════════════════════════
# COUNT TAB
# ════════════════════════════════════════════════════════════════════════════

with tab_count:
    st.markdown("## Count Leukocytes")
    st.markdown("<p>Upload an image and the CNN returns how many leukocytes it thinks are in it.</p>", unsafe_allow_html=True)

    file = st.file_uploader("Upload image", type=["tif","tiff","png","jpg","jpeg"], key="count_up")

    if file:
        if not os.path.exists(WEIGHTS_FILE):
            st.warning("⚠️ Model not trained yet — result will be random.")

        model = get_model()

        with st.spinner("Running CNN..."):
            x     = preprocess_image(file, size=IMG_SIZE)
            pred  = model.forward(x)
            count = max(0, int(round(float(pred.flatten()[0]))))
            raw   = float(pred.flatten()[0])
            st.session_state.last_count = count

        orig = Image.open(file).convert("RGB")

        c1, c2 = st.columns([1, 1])
        with c1:
            st.image(orig, caption="Uploaded image", use_column_width=True)
        with c2:
            st.markdown("<br><br>", unsafe_allow_html=True)
            st.markdown(f"<div class='count-big'>{count}</div>", unsafe_allow_html=True)
            st.markdown("<p style='text-align:center;color:#4a6070;font-size:1.2rem;'>leukocytes detected</p>", unsafe_allow_html=True)
            st.markdown(f"<p style='text-align:center;color:#2a4050;font-family:monospace;'>raw output: {raw:.4f}</p>", unsafe_allow_html=True)

    else:
        st.markdown("<br><p style='color:#2a4050;text-align:center;'>Upload an image to count</p>", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# TRAIN TAB
# ════════════════════════════════════════════════════════════════════════════

with tab_train:
    st.markdown("## Train CNN")
    st.markdown("<p>Point to your dataset folder containing images and labels.csv.</p>", unsafe_allow_html=True)

    dataset_path = st.text_input("Dataset folder path", "leukocyte_dataset")

    tc1, tc2 = st.columns(2)
    with tc1:
        epochs     = st.slider("Epochs",        1, 200, 20)
        batch_size = st.select_slider("Batch size", [1, 2, 4, 8, 16], value=8)
    with tc2:
        lr       = st.select_slider("Learning rate", [0.00001, 0.0001, 0.0005, 0.001, 0.005], value=0.001)
        img_size = st.select_slider("Image size",    [64, 128], value=128)

    auto_lr = st.toggle("Auto-adjust learning rate", value=True,
                         help="Halves lr when zigzagging, boosts when flat.")

    btn_c, sav_c, rst_c = st.columns([3, 1, 1])
    with btn_c:
        train_btn = st.button("▶ Start Training")
    with sav_c:
        if st.button("💾 Save now"):
            if st.session_state.model is not None:
                save_model(st.session_state.model)
                st.success("Saved!")
            else:
                st.warning("No model to save yet.")
    with rst_c:
        if st.button("Reset weights"):
            if os.path.exists(WEIGHTS_FILE):
                os.remove(WEIGHTS_FILE)
            st.session_state.model          = CountCNN()
            st.session_state.train_log      = []
            st.session_state.loss_history   = []
            st.session_state.trained_epochs = 0
            st.session_state.last_val_loss  = None
            st.success("Reset.")
            st.rerun()

    if train_btn:
        csv_path = os.path.join(dataset_path, "labels.csv")
        if not os.path.exists(csv_path):
            st.error(f"labels.csv not found in '{dataset_path}'. Run leukocyte_generator.py first.")
        else:
            with st.spinner("Loading dataset..."):
                X, Y = load_dataset(dataset_path, csv_path, size=img_size)

            if X is None:
                st.error("No images could be loaded.")
            else:
                n     = len(X)
                split = int(n * 0.8)
                perm  = np.random.permutation(n)
                X, Y  = X[perm], Y[perm]
                X_tr, X_te = X[:split], X[split:]
                Y_tr, Y_te = Y[:split], Y[split:]

                st.info(f"Loaded {n} images — {len(X_tr)} train / {len(X_te)} val")

                prog      = st.progress(0)
                status    = st.empty()
                log_box   = st.empty()
                chart_ph  = st.empty()

                log_lines    = list(st.session_state.train_log)
                loss_history = list(st.session_state.loss_history)
                model        = get_model()
                current_lr   = lr
                val_loss     = 0.0

                # Simple adaptive scheduler state
                recent_losses = []
                min_lr        = 1e-6
                max_lr        = 0.01

                log_lines.append(f"{'Epoch':>6}  {'Train Loss':>12}  {'Val Loss':>10}  {'LR':>10}")
                log_lines.append("─" * 45)

                for epoch in range(1, epochs + 1):
                    ep_loss   = 0.0
                    n_batches = 0
                    perm_e    = np.random.permutation(len(X_tr))

                    for i in range(0, len(X_tr), batch_size):
                        b          = perm_e[i:i+batch_size]
                        pred       = model.forward(X_tr[b])
                        loss, grad = count_loss(pred, Y_tr[b])
                        ep_loss   += loss
                        n_batches += 1
                        model.backward(grad)
                        model.update(current_lr)

                    ep_loss_avg = ep_loss / max(1, n_batches)
                    prog.progress(epoch / epochs)

                    vp       = model.forward(X_te)
                    val_loss, _ = count_loss(vp, Y_te)
                    val_loss = float(val_loss)

                    # Auto lr adjustment
                    if auto_lr:
                        recent_losses.append(val_loss)
                        if len(recent_losses) > 4:
                            recent_losses.pop(0)
                        if len(recent_losses) == 4:
                            diffs = [recent_losses[i+1] - recent_losses[i] for i in range(3)]
                            signs = [1 if d > 0 else -1 for d in diffs]
                            zigzag = all(signs[i] != signs[i+1] for i in range(2))
                            flat   = abs(recent_losses[-1] - recent_losses[0]) < abs(recent_losses[0]) * 0.005
                            old_lr = current_lr
                            if zigzag:
                                current_lr = max(min_lr, current_lr * 0.5)
                            elif flat:
                                current_lr = min(max_lr, current_lr * 1.3)
                            if current_lr != old_lr:
                                log_lines.append(f"  {'zigzag' if zigzag else 'flat'} → lr {old_lr:.6f} → {current_lr:.6f}")

                    loss_history.append((
                        st.session_state.trained_epochs + epoch,
                        round(ep_loss_avg, 4),
                        round(val_loss, 4),
                    ))

                    log_lines.append(
                        f"{st.session_state.trained_epochs+epoch:>6}  {ep_loss_avg:>12.4f}  {val_loss:>10.4f}  {current_lr:>10.6f}"
                    )
                    status.markdown(f"**Epoch {epoch}/{epochs}** — train `{ep_loss_avg:.4f}` — val `{val_loss:.4f}` — lr `{current_lr:.6f}`")
                    log_box.markdown("<div class='log-box'>" + "\n".join(log_lines) + "</div>", unsafe_allow_html=True)

                    if len(loss_history) > 1:
                        ep_ns = [h[0] for h in loss_history]
                        trl   = [h[1] for h in loss_history]
                        vl    = [h[2] for h in loss_history]
                        chart_ph.line_chart({"Train loss": dict(zip(ep_ns, trl)), "Val loss": dict(zip(ep_ns, vl))})

                save_model(model)
                st.session_state.model           = model
                st.session_state.trained_epochs += epochs
                st.session_state.last_val_loss   = val_loss
                st.session_state.train_log       = log_lines
                st.session_state.loss_history    = loss_history

                prog.empty(); status.empty()
                st.success(f"Done! Val loss: {val_loss:.4f}")
                st.rerun()

    if st.session_state.train_log:
        st.markdown("### Training log")
        st.markdown("<div class='log-box'>" + "\n".join(st.session_state.train_log) + "</div>", unsafe_allow_html=True)

    if len(st.session_state.loss_history) > 1:
        st.markdown("### Loss history")
        h    = st.session_state.loss_history
        ep_n = [x[0] for x in h]
        trl  = [x[1] for x in h]
        vl   = [x[2] for x in h]
        st.line_chart({"Train loss": dict(zip(ep_n, trl)), "Val loss": dict(zip(ep_n, vl))})