"""
app.py — Leukocyte Analyzer
=============================
Run:
    pip install streamlit Pillow numpy
    streamlit run app.py
"""

import streamlit as st
import numpy as np
from PIL import Image, ImageDraw
import os, sys, io, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cnn_model_v3 import (
    LeukocyteCNN, load_dataset, save_model, load_model,
    preprocess_image, detection_loss, decode_output,
    AdaptiveScheduler,
    WEIGHTS_FILE, IMG_SIZE, MAX_CELLS, CONF_THRESH,
)

# ── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(page_title="Leukocyte Analyzer", page_icon="🔬", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=DM+Sans:wght@300;400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.main { background: #080c10; }
.block-container { padding: 2rem 2.5rem; max-width: 1400px; }
h1 { font-size:2.2rem !important; font-weight:700 !important; color:#e8f4f8; letter-spacing:-0.5px; }
h2 { font-size:1.3rem !important; font-weight:600 !important; color:#c8dde8; }
h3 { font-size:1rem  !important; font-weight:600 !important; color:#a0bcc8; }
p  { color:#8099a8; }
.stat-card { background:#0d1318; border:1px solid #1a2530; border-radius:10px; padding:1rem 1.4rem; text-align:center; }
.stat-val  { font-size:1.8rem; font-weight:700; color:#4fc3f7; font-family:'JetBrains Mono',monospace; }
.stat-lbl  { font-size:0.72rem; color:#4a6070; text-transform:uppercase; letter-spacing:1.2px; margin-top:3px; }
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
    ("model", None), ("trained_epochs", 0), ("last_val_loss", None),
    ("last_count", None), ("train_log", []), ("loss_history", []),
]:
    if key not in st.session_state:
        st.session_state[key] = val


def get_model():
    if st.session_state.model is None:
        st.session_state.model = load_model() if os.path.exists(WEIGHTS_FILE) else LeukocyteCNN()
    return st.session_state.model


# ── Header ───────────────────────────────────────────────────────────────────

st.markdown("# 🔬 Leukocyte Analyzer")
st.markdown("<p style='color:#4a6070;margin-top:-0.8rem;margin-bottom:1.5rem;'>Direct regression CNN — outputs count, position (x,y), and radius entirely from the model</p>", unsafe_allow_html=True)

hc1, hc2, hc3, hc4 = st.columns(4)
with hc1:
    has_w = os.path.exists(WEIGHTS_FILE)
    st.markdown(f"<div class='stat-card'><div class='stat-val' style='color:{'#4ade80' if has_w else '#f87171'};font-size:1rem;'>{'● Trained' if has_w else '○ Untrained'}</div><div class='stat-lbl'>CNN Status</div></div>", unsafe_allow_html=True)
with hc2:
    st.markdown(f"<div class='stat-card'><div class='stat-val'>{st.session_state.trained_epochs}</div><div class='stat-lbl'>Epochs trained</div></div>", unsafe_allow_html=True)
with hc3:
    ls = f"{st.session_state.last_val_loss:.4f}" if st.session_state.last_val_loss else "—"
    st.markdown(f"<div class='stat-card'><div class='stat-val'>{ls}</div><div class='stat-lbl'>Last val loss</div></div>", unsafe_allow_html=True)
with hc4:
    cs = str(st.session_state.last_count) if st.session_state.last_count is not None else "—"
    st.markdown(f"<div class='stat-card'><div class='stat-val'>{cs}</div><div class='stat-lbl'>Last cell count</div></div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
tab_analyze, tab_train = st.tabs(["🧬 Analyze Image", "🏋️ Train CNN"])


# ════════════════════════════════════════════════════════════════════════════
# ANALYZE
# ════════════════════════════════════════════════════════════════════════════

with tab_analyze:
    st.markdown("## Analyze Image")
    st.markdown("<p>Upload an image. The CNN directly outputs the position, radius, and confidence of every leukocyte — no sliders, no post-processing.</p>", unsafe_allow_html=True)

    file = st.file_uploader("Upload image", type=["tif","tiff","png","jpg","jpeg"], key="analyze_up")

    if file:
        if not os.path.exists(WEIGHTS_FILE):
            st.warning("⚠️ Model has not been trained yet — results will be random. Train it first.")

        model = get_model()

        with st.spinner("Running CNN..."):
            x      = preprocess_image(file, size=IMG_SIZE)
            raw    = model.forward(x)[0]          # (MAX_CELLS*4,)
            cells  = decode_output(raw, img_size=IMG_SIZE, conf_thresh=CONF_THRESH)
            count  = len(cells)
            st.session_state.last_count = count

        # ── Images ──────────────────────────────────────────────────────────
        # Load original at its natural size for display
        orig_pil     = Image.open(file).convert("RGB")
        display_w, display_h = orig_pil.size

        # Scale factor from model space (IMG_SIZE) to display space
        scale_x = display_w / IMG_SIZE
        scale_y = display_h / IMG_SIZE

        annotated = orig_pil.copy()
        draw      = ImageDraw.Draw(annotated)

        def conf_color(c):
            if c >= 0.7:   return (80, 220, 100)
            elif c >= 0.4: return (255, 200, 50)
            else:          return (255, 80, 80)

        for i, cell in enumerate(cells):
            # Scale from model pixel space → display pixel space
            cx = int(cell["x"] * scale_x)
            cy = int(cell["y"] * scale_y)
            r  = int(cell["radius"] * ((scale_x + scale_y) / 2))
            col = conf_color(cell["confidence"])
            draw.ellipse([cx-r, cy-r, cx+r, cy+r], outline=col, width=max(2, r//6))
            draw.text((cx-4, cy-r-13), str(i+1), fill=(255, 255, 80))

        st.markdown(f"## 🔢 {count} leukocyte{'s' if count != 1 else ''} detected")

        ic1, ic2 = st.columns(2)
        with ic1:
            st.image(orig_pil,  caption="Original image",      use_column_width=True)
        with ic2:
            st.image(annotated, caption="Detected leukocytes", use_column_width=True)

        buf = io.BytesIO()
        annotated.save(buf, format="PNG")
        st.download_button("⬇ Download annotated image", buf.getvalue(),
                           "leukocytes_detected.png", "image/png")

        # ── Cell list ────────────────────────────────────────────────────────
        st.markdown("")
        st.markdown("### Detected leukocytes")

        if cells:
            st.markdown(f"**{count} cell{'s' if count != 1 else ''} found.** All values are directly from the CNN output. Coordinates in pixels (0,0 = top-left).")
            st.markdown("")

            h0,h1,h2,h3,h4 = st.columns([0.4, 0.8, 0.8, 0.9, 1.8])
            for col, label in zip([h0,h1,h2,h3,h4], ["**#**","**X (px)**","**Y (px)**","**Radius (px)**","**Confidence**"]):
                col.markdown(label)
            st.divider()

            for i, cell in enumerate(cells):
                col     = conf_color(cell["confidence"])
                hex_col = "#{:02x}{:02x}{:02x}".format(*col)
                c0,c1,c2,c3,c4 = st.columns([0.4, 0.8, 0.8, 0.9, 1.8])
                c0.markdown(f"<span style='color:{hex_col};font-weight:700;font-size:1.1rem;'>{i+1}</span>", unsafe_allow_html=True)
                c1.markdown(f"`{cell['x']}`")
                c2.markdown(f"`{cell['y']}`")
                c3.markdown(f"`{cell['radius']} px`")
                pct = int(cell["confidence"] * 100)
                c4.markdown(
                    f"<div style='background:#0d1318;border-radius:4px;overflow:hidden;height:20px;'>"
                    f"<div style='width:{pct}%;background:{hex_col};height:20px;border-radius:4px;'></div></div>"
                    f"<small style='color:#4a6070;font-family:monospace;'>{cell['confidence']:.3f}</small>",
                    unsafe_allow_html=True
                )

            if count > 1:
                st.markdown("")
                st.markdown("### Summary")
                confs = [c["confidence"] for c in cells]
                radii = [c["radius"]     for c in cells]
                s1,s2,s3,s4 = st.columns(4)
                s1.metric("Avg confidence", f"{np.mean(confs):.3f}")
                s2.metric("Avg radius",     f"{np.mean(radii):.1f} px")
                s3.metric("Largest cell",   f"{max(radii)} px")
                s4.metric("Smallest cell",  f"{min(radii)} px")

            # ── Raw output table ─────────────────────────────────────────────
            with st.expander("🔍 Raw CNN output (all slots)"):
                st.markdown("Every slot the model evaluated, including empty ones.")
                rh0,rh1,rh2,rh3,rh4 = st.columns([0.4,0.8,0.8,0.8,0.9])
                for col, label in zip([rh0,rh1,rh2,rh3,rh4], ["**Slot**","**Conf**","**X (px)**","**Y (px)**","**Radius**"]):
                    col.markdown(label)
                st.divider()
                for slot in range(MAX_CELLS):
                    i    = slot * 4
                    conf = float(raw[i])
                    px   = int(round(float(raw[i+1]) * IMG_SIZE))
                    py   = int(round(float(raw[i+2]) * IMG_SIZE))
                    pr   = int(round(float(raw[i+3]) * IMG_SIZE))
                    active = conf >= CONF_THRESH
                    rc0,rc1,rc2,rc3,rc4 = st.columns([0.4,0.8,0.8,0.8,0.9])
                    style = "color:#4fc3f7;font-weight:700;" if active else "color:#2a4050;"
                    rc0.markdown(f"<span style='{style}'>{slot}</span>", unsafe_allow_html=True)
                    rc1.markdown(f"<span style='{style}'>`{conf:.3f}`</span>", unsafe_allow_html=True)
                    rc2.markdown(f"<span style='{style}'>`{px}`</span>", unsafe_allow_html=True)
                    rc3.markdown(f"<span style='{style}'>`{py}`</span>", unsafe_allow_html=True)
                    rc4.markdown(f"<span style='{style}'>`{pr} px`</span>", unsafe_allow_html=True)

        else:
            st.info(f"No cells detected. The model returned confidence < {CONF_THRESH} for all slots. The model may need more training.")

            with st.expander("🔍 Raw CNN output (all slots)"):
                st.markdown("All slot outputs — all below the detection threshold.")
                for slot in range(MAX_CELLS):
                    i    = slot * 4
                    conf = float(raw[i])
                    px   = int(round(float(raw[i+1]) * IMG_SIZE))
                    py   = int(round(float(raw[i+2]) * IMG_SIZE))
                    pr   = int(round(float(raw[i+3]) * IMG_SIZE))
                    st.markdown(f"Slot {slot} — conf: `{conf:.3f}` x: `{px}` y: `{py}` r: `{pr}px`")

    else:
        st.markdown("<br><p style='color:#2a4050;text-align:center;'>Upload an image to analyze</p>", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# TRAIN
# ════════════════════════════════════════════════════════════════════════════

with tab_train:
    st.markdown("## Train CNN")
    st.markdown("<p>Point to your dataset. Training log and loss graph update every 30 seconds.</p>", unsafe_allow_html=True)

    dataset_path = st.text_input("Dataset folder path", "leukocyte_dataset")

    tc1, tc2 = st.columns(2)
    with tc1:
        epochs     = st.slider("Epochs",     1, 200, 20)
        batch_size = st.select_slider("Batch size", [1, 2, 4, 8], value=4)
        img_size   = st.select_slider("Image size", [64, 128], value=128)
    with tc2:
        st.markdown("**Learning rates**")
        lr_base = st.select_slider("Base lr (conv + FC layers)", [0.00001, 0.0001, 0.0005, 0.001, 0.005], value=0.001)
        lr_conf = st.select_slider("Confidence lr",              [0.00001, 0.0001, 0.0005, 0.001, 0.005], value=0.001)
        lr_x    = st.select_slider("X position lr",              [0.00001, 0.0001, 0.0005, 0.001, 0.005, 0.01], value=0.005)
        lr_y    = st.select_slider("Y position lr",              [0.00001, 0.0001, 0.0005, 0.001, 0.005, 0.01], value=0.005)
        lr_r    = st.select_slider("Radius lr",                  [0.00001, 0.0001, 0.0005, 0.001, 0.005], value=0.001)

    lr_schedule = {"base": lr_base, "conf": lr_conf, "x": lr_x, "y": lr_y, "r": lr_r}

    auto_lr = st.toggle("Auto-adjust learning rates", value=True,
                         help="Automatically increases lr when flat, decreases when zigzagging.")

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
            st.session_state.model          = LeukocyteCNN()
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

                prog     = st.progress(0)
                status   = st.empty()
                log_box  = st.empty()
                chart_ph = st.empty()

                log_lines    = list(st.session_state.train_log)
                loss_history = list(st.session_state.loss_history)
                model        = get_model()
                last_update  = time.time()
                val_loss     = 0.0

                # Init scheduler
                scheduler = AdaptiveScheduler(lr_schedule) if auto_lr else None

                log_lines.append(f"{'Epoch':>6}  {'Train Loss':>12}  {'Val Loss':>10}")
                log_lines.append("─" * 34)

                for epoch in range(1, epochs + 1):
                    ep_loss   = 0.0
                    n_batches = 0
                    perm_e    = np.random.permutation(len(X_tr))

                    for i in range(0, len(X_tr), batch_size):
                        b          = perm_e[i:i+batch_size]
                        pred       = model.forward(X_tr[b])
                        loss, grad, _ = detection_loss(pred, Y_tr[b])
                        ep_loss   += loss
                        n_batches += 1
                        model.backward(grad)
                        model.update(lr_schedule)

                    ep_loss_avg = ep_loss / max(1, n_batches)
                    prog.progress(epoch / epochs)

                    vp                      = model.forward(X_te)
                    val_loss, _, breakdown  = detection_loss(vp, Y_te)
                    val_loss                = float(val_loss)

                    # Step scheduler
                    if scheduler:
                        scheduler.step(breakdown)
                        adj_log = scheduler.pop_log()
                        for entry in adj_log:
                            log_lines.append(entry)
                        lr_schedule = scheduler.get_lr_schedule()

                    loss_history.append((
                        st.session_state.trained_epochs + epoch,
                        round(ep_loss_avg, 4),
                        round(val_loss, 4),
                        breakdown,
                    ))

                    now = time.time()
                    if True:  # update every epoch
                        last_update = now
                        log_lines.append(
                            f"{st.session_state.trained_epochs+epoch:>6}  {ep_loss_avg:>12.4f}  {val_loss:>10.4f}"
                        )
                        status.markdown(f"**Epoch {epoch}/{epochs}** — train `{ep_loss_avg:.4f}` — val `{val_loss:.4f}`")
                        log_box.markdown("<div class='log-box'>" + "\n".join(log_lines) + "</div>", unsafe_allow_html=True)

                        if len(loss_history) > 1:
                            ep_ns = [h[0] for h in loss_history]
                            trl   = [h[1] for h in loss_history]
                            vl    = [h[2] for h in loss_history]

                            # Combined loss
                            chart_ph.line_chart({"Train loss": dict(zip(ep_ns, trl)), "Val loss": dict(zip(ep_ns, vl))})

                            # Per-component breakdown — updates every epoch
                            if len(loss_history[0]) > 3:
                                bd_labels = {"conf": "Confidence", "x": "X position", "y": "Y position", "r": "Radius"}
                                gc1, gc2, gc3, gc4 = chart_ph.columns(4)
                                for key, col in zip(bd_labels, [gc1, gc2, gc3, gc4]):
                                    vals = [h[3][key] for h in loss_history]
                                    col.markdown(f"**{bd_labels[key]}**")
                                    col.line_chart({bd_labels[key]: dict(zip(ep_ns, vals))})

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

        if len(h[0]) > 3:
            st.markdown("### Per-component val loss")
            gc1, gc2, gc3, gc4 = st.columns(4)
            bd_map = {"conf": ("Confidence", gc1), "x": ("X position", gc2), "y": ("Y position", gc3), "r": ("Radius", gc4)}
            for key, (label, col) in bd_map.items():
                vals = [x[3][key] for x in h if len(x) > 3]
                col.markdown(f"**{label}**")
                col.line_chart({label: dict(zip(ep_n[-len(vals):], vals))})