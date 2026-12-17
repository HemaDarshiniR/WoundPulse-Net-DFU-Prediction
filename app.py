import os
import base64
import datetime
from io import BytesIO

import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow.keras.applications.densenet import preprocess_input
from woundpulse_model import WoundPulseNet

st.set_page_config(
    page_title="WoundPulse-Net | Diabetic Foot Wound Grading",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CLASS_NAMES = ["Grade 1", "Grade 2", "Grade 3", "Grade 4"]

# Edit these so they match the grading scheme used in your dataset / report.
GRADE_INFO = {
    "Grade 1": "Superficial ulcer limited to the skin surface.",
    "Grade 2": "Deeper ulcer reaching tendon, joint capsule or deep fascia, without abscess.",
    "Grade 3": "Deep ulcer with abscess, osteomyelitis or joint sepsis.",
    "Grade 4": "Localized gangrene of the forefoot or heel.",
}
GRADE_COLORS = ["#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"]
LOW_CONFIDENCE = 60.0  # below this score, the app asks for a clearer image

MODEL_PATH = os.environ.get(
    "WOUNDPULSE_WEIGHTS",
    os.path.join(os.path.dirname(__file__), "best_woundpulse_v2.weights.h5"),
)

# ---------------------------------------------------------------------------
# Background: soft aqua wash, drifting glow, faint pulse line (all inline SVG,
# no external image files needed).
# ---------------------------------------------------------------------------
_BG_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' width='1600' height='900' viewBox='0 0 1600 900'>"
    "<defs>"
    "<radialGradient id='a' cx='20%' cy='15%' r='45%'><stop offset='0' stop-color='#7fd8d4' stop-opacity='.55'/>"
    "<stop offset='1' stop-color='#7fd8d4' stop-opacity='0'/></radialGradient>"
    "<radialGradient id='b' cx='85%' cy='30%' r='40%'><stop offset='0' stop-color='#8fb8f0' stop-opacity='.40'/>"
    "<stop offset='1' stop-color='#8fb8f0' stop-opacity='0'/></radialGradient>"
    "<radialGradient id='c' cx='55%' cy='95%' r='45%'><stop offset='0' stop-color='#b7ecd9' stop-opacity='.55'/>"
    "<stop offset='1' stop-color='#b7ecd9' stop-opacity='0'/></radialGradient>"
    "</defs>"
    "<rect width='1600' height='900' fill='#eef7f8'/>"
    "<rect width='1600' height='900' fill='url(#a)'/>"
    "<rect width='1600' height='900' fill='url(#b)'/>"
    "<rect width='1600' height='900' fill='url(#c)'/>"
    "<path d='M0 640 H420 L460 640 L490 560 L530 730 L570 600 L600 640 H980 L1020 640 L1050 570 L1090 715 L1130 610 L1160 640 H1600' "
    "fill='none' stroke='#087e8b' stroke-opacity='.10' stroke-width='3' stroke-linejoin='round'/>"
    "<path d='M0 250 H300 L330 250 L355 195 L385 305 L415 225 L440 250 H900 L930 250 L955 205 L985 290 L1010 235 L1030 250 H1600' "
    "fill='none' stroke='#073b4c' stroke-opacity='.06' stroke-width='2' stroke-linejoin='round'/>"
    "</svg>"
)
_BG_URI = "data:image/svg+xml;base64," + base64.b64encode(_BG_SVG.encode()).decode()

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=Manrope:wght@400;500;600;700&display=swap');

:root {{
  --ink: #0c2a36;
  --muted: #55707d;
  --teal: #087e8b;
  --teal-dark: #065f69;
  --deep: #073b4c;
  --line: #d6e6ea;
}}

html, body, [class*="css"], .stApp {{
  font-family: 'Manrope', system-ui, sans-serif;
  color: var(--ink);
}}
h1, h2, h3, .display {{
  font-family: 'Bricolage Grotesque', 'Manrope', sans-serif;
  letter-spacing: -.02em;
}}

.stApp {{
  background: url("{_BG_URI}") center top / cover fixed no-repeat, #eef7f8;
}}
header[data-testid="stHeader"], footer, #MainMenu, [data-testid="stToolbar"] {{
  visibility: hidden; height: 0;
}}
.block-container {{
  max-width: 1080px;
  padding-top: 0 !important;
  padding-bottom: 2rem;
}}
html {{ scroll-behavior: smooth; }}

/* ---------- Top navigation ---------- */
.topnav {{
  position: sticky; top: 0; z-index: 50;
  display: flex; align-items: center; justify-content: space-between;
  margin: 0 -1rem 0 -1rem; padding: .85rem 1.4rem;
  background: rgba(238, 247, 248, .82);
  backdrop-filter: blur(10px);
  border-bottom: 1px solid var(--line);
}}
.brand {{ font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 1.15rem; color: var(--deep); }}
.brand span {{ color: var(--teal); }}
.topnav nav a {{
  color: var(--ink); text-decoration: none; font-weight: 600; font-size: .92rem;
  margin-left: 1.4rem; padding-bottom: 2px; border-bottom: 2px solid transparent;
}}
.topnav nav a:hover {{ border-bottom-color: var(--teal); }}
.topnav nav a.cta {{
  background: var(--teal); color: white; padding: .45rem .95rem; border-radius: 999px; border: 0;
}}
.topnav nav a.cta:hover {{ background: var(--teal-dark); }}

/* ---------- Hero ---------- */
.hero {{
  display: grid; grid-template-columns: 1.15fr .85fr; gap: 2rem; align-items: center;
  padding: 4.2rem 0 3rem 0;
}}
.hero h1 {{
  font-size: clamp(2.3rem, 5vw, 3.7rem); line-height: 1.04; margin: 0 0 1rem 0;
  font-weight: 800; color: var(--deep);
}}
.hero p.lead {{ font-size: 1.12rem; line-height: 1.6; color: var(--muted); max-width: 34rem; margin: 0 0 1.6rem 0; }}
.btn {{
  display: inline-block; text-decoration: none; font-weight: 700; border-radius: 12px;
  padding: .8rem 1.4rem; margin-right: .6rem;
}}
.btn.primary {{ background: var(--teal); color: white; box-shadow: 0 8px 20px rgba(8,126,139,.28); }}
.btn.primary:hover {{ background: var(--teal-dark); }}
.btn.ghost {{ color: var(--deep); border: 1.5px solid var(--deep); }}
.btn.ghost:hover {{ background: rgba(7,59,76,.06); }}

.pulse-card {{
  background: linear-gradient(150deg, #073b4c 0%, #087e8b 100%);
  border-radius: 26px; padding: 1.6rem; color: white;
  box-shadow: 0 24px 50px rgba(7,59,76,.25);
}}
.pulse-card .row {{ display: flex; justify-content: space-between; font-size: .88rem; color: #cdeef0; }}
.pulse-card .big {{ font-family: 'Bricolage Grotesque', sans-serif; font-size: 2.6rem; font-weight: 800; margin: .3rem 0 .2rem 0; }}
.pulse-card svg {{ width: 100%; height: 90px; margin-top: .6rem; }}
.pulse-card path {{
  fill: none; stroke: #9ff3ea; stroke-width: 3; stroke-linecap: round; stroke-linejoin: round;
  stroke-dasharray: 900; stroke-dashoffset: 900; animation: draw 2.4s ease-out .3s forwards;
}}
@keyframes draw {{ to {{ stroke-dashoffset: 0; }} }}
@media (prefers-reduced-motion: reduce) {{
  .pulse-card path {{ animation: none; stroke-dashoffset: 0; }}
  html {{ scroll-behavior: auto; }}
}}

/* ---------- Generic sections ---------- */
.section {{ padding: 2.6rem 0 .6rem 0; scroll-margin-top: 70px; }}
.section h2 {{ font-size: 2rem; font-weight: 800; color: var(--deep); margin: 0 0 .4rem 0; }}
.section .sub {{ color: var(--muted); max-width: 40rem; line-height: 1.6; margin-bottom: 1.4rem; }}

.steps {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; }}
.step {{
  background: rgba(255,255,255,.82); border: 1px solid var(--line); border-radius: 18px;
  padding: 1.3rem 1.3rem 1.2rem 1.3rem;
}}
.step .n {{
  width: 34px; height: 34px; border-radius: 50%; background: var(--deep); color: white;
  display: flex; align-items: center; justify-content: center; font-weight: 800; margin-bottom: .7rem;
}}
.step h3 {{ margin: 0 0 .3rem 0; font-size: 1.1rem; color: var(--deep); }}
.step p {{ margin: 0; color: var(--muted); font-size: .95rem; line-height: 1.55; }}

.grades {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; }}
.grade {{
  background: rgba(255,255,255,.85); border: 1px solid var(--line); border-radius: 16px;
  padding: 1.1rem 1.1rem 1rem 1.1rem; border-top-width: 5px;
}}
.grade h3 {{ margin: 0 0 .35rem 0; font-size: 1.05rem; }}
.grade p {{ margin: 0; color: var(--muted); font-size: .9rem; line-height: 1.5; }}

/* ---------- Analyzer ---------- */
.analyzer-head {{
  background: rgba(255,255,255,.86); border: 1px solid var(--line); border-radius: 22px;
  padding: 1.5rem 1.6rem; margin-bottom: 1rem;
}}
.analyzer-head h2 {{ margin: 0 0 .3rem 0; }}
[data-testid="stFileUploader"] {{
  background: rgba(255,255,255,.9); border: 2px dashed #8dbac6; border-radius: 18px; padding: 1rem;
}}
[data-testid="stFileUploader"]:hover {{ border-color: var(--teal); }}
div.stButton > button, div.stDownloadButton > button {{
  width: 100%; border-radius: 12px; border: 0; padding: .8rem 1rem; font-weight: 700;
  background: var(--teal); color: white; box-shadow: 0 8px 18px rgba(8,126,139,.22);
}}
div.stButton > button:hover, div.stDownloadButton > button:hover {{
  background: var(--teal-dark); color: white; border: 0;
}}
div.stButton > button:focus-visible, div.stDownloadButton > button:focus-visible {{
  outline: 3px solid #9ff3ea; outline-offset: 2px;
}}
[data-testid="stImage"] img {{ border-radius: 16px; box-shadow: 0 10px 26px rgba(7,59,76,.16); }}

.meta {{
  background: rgba(255,255,255,.88); border: 1px solid var(--line); border-radius: 16px; padding: 1rem 1.2rem;
}}
.meta div {{ display: flex; justify-content: space-between; padding: .35rem 0; border-bottom: 1px dashed var(--line); font-size: .93rem; }}
.meta div:last-child {{ border-bottom: 0; }}
.meta b {{ color: var(--deep); }}

.result {{
  border-radius: 22px; padding: 1.6rem 1.8rem; color: white; margin: 1.2rem 0 1rem 0;
  box-shadow: 0 18px 40px rgba(7,59,76,.2);
}}
.result .label {{ font-size: .92rem; opacity: .9; }}
.result .grade-name {{ font-family: 'Bricolage Grotesque', sans-serif; font-size: 2.6rem; font-weight: 800; line-height: 1.1; }}
.result .desc {{ margin-top: .4rem; font-size: 1rem; opacity: .95; }}
.result .score {{
  display: inline-block; margin-top: .9rem; background: rgba(255,255,255,.2);
  padding: .35rem .9rem; border-radius: 999px; font-weight: 700;
}}

.bar-row {{ margin: .7rem 0; }}
.bar-top {{ display: flex; justify-content: space-between; font-weight: 600; font-size: .95rem; margin-bottom: .25rem; }}
.bar-track {{ height: 12px; border-radius: 999px; background: #dfeaee; overflow: hidden; }}
.bar-fill {{ height: 100%; border-radius: 999px; }}

.notice {{
  background: #fff7e8; border: 1px solid #f1d9a4; color: #6b4e0a; border-radius: 14px;
  padding: .9rem 1.1rem; font-size: .93rem; line-height: 1.5; margin-top: 1rem;
}}
.warn {{
  background: #fdecea; border: 1px solid #f3b7b0; color: #7a1f14; border-radius: 14px;
  padding: .9rem 1.1rem; font-size: .93rem; line-height: 1.5; margin-bottom: .8rem;
}}

[data-testid="stExpander"] {{
  background: rgba(255,255,255,.88); border: 1px solid var(--line); border-radius: 14px;
}}

.footer {{
  margin-top: 3rem; padding: 1.6rem 0 .5rem 0; border-top: 1px solid var(--line);
  text-align: center; color: #6a808c; font-size: .85rem; line-height: 1.7;
}}
.footer b {{ color: var(--deep); }}

@media (max-width: 820px) {{
  .hero, .steps, .grades {{ grid-template-columns: 1fr; }}
  .topnav nav a:not(.cta) {{ display: none; }}
  .hero {{ padding-top: 2.4rem; }}
}}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Navigation + hero
# ---------------------------------------------------------------------------
st.markdown(
    """
<div class="topnav">
  <div class="brand">Wound<span>Pulse</span>-Net</div>
  <nav>
    <a href="#about">About</a>
    <a href="#how">How it works</a>
    <a href="#grades">Grades</a>
    <a href="#faq">FAQ</a>
    <a class="cta" href="#analyze">Analyze an image</a>
  </nav>
</div>
<div class="hero">
  <div>
    <h1>Grade diabetic foot wounds from a single photo</h1>
    <p class="lead">WoundPulse-Net is a deep learning model built on a DenseNet backbone. Upload a wound image and get a predicted grade with a probability score for every class in seconds.</p>
    <a class="btn primary" href="#analyze">Upload an image</a>
    <a class="btn ghost" href="#how">See how it works</a>
  </div>
  <div class="pulse-card">
    <div class="row"><span>Model</span><span>WoundPulse-Net V2</span></div>
    <div class="big">4 grades</div>
    <div class="row"><span>Input size</span><span>224 × 224 px</span></div>
    <svg viewBox="0 0 400 90" preserveAspectRatio="none" aria-hidden="true">
      <path d="M0 50 H120 L140 50 L155 15 L175 82 L195 30 L210 50 H400"/>
    </svg>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# About / how it works / grades
# ---------------------------------------------------------------------------
st.markdown(
    """
<div class="section" id="about">
  <h2>Built to support early wound assessment</h2>
  <div class="sub">Diabetic foot ulcers can worsen quickly when they are noticed late. This project explores whether a trained image classifier can help sort wound photos into severity grades, as a research and learning tool.</div>
</div>
<div class="section" id="how">
  <h2>How it works</h2>
  <div class="steps">
    <div class="step"><div class="n">1</div><h3>Upload a photo</h3><p>Choose a clear, well-lit JPG, PNG or WEBP image of the wound.</p></div>
    <div class="step"><div class="n">2</div><h3>Model analysis</h3><p>The image is resized to 224 × 224, normalised and passed through WoundPulse-Net.</p></div>
    <div class="step"><div class="n">3</div><h3>Read the result</h3><p>See the predicted grade, the probability for each grade, and download a short report.</p></div>
  </div>
</div>
<div class="section" id="grades">
  <h2>The four grades</h2>
  <div class="sub">Short descriptions of what each grade represents.</div>
  <div class="grades">
"""
    + "".join(
        f'<div class="grade" style="border-top-color:{GRADE_COLORS[i]}"><h3>{n}</h3><p>{GRADE_INFO[n]}</p></div>'
        for i, n in enumerate(CLASS_NAMES)
    )
    + """
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading WoundPulse-Net model…")
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model weights not found at: {MODEL_PATH}. "
            "Check that best_woundpulse_v2.weights.h5 is in the application folder "
            "or set WOUNDPULSE_WEIGHTS to its location."
        )
    model = WoundPulseNet(
        num_classes=4,
        backbone_trainable_layers=80,
        max_steps=4,
    )
    model(tf.zeros((1, 224, 224, 3)), training=False)
    model.load_weights(MODEL_PATH)
    return model


def build_report(filename, pred_name, confidence, probs):
    lines = [
        "WoundPulse-Net V2 - Prediction report",
        f"Generated: {datetime.datetime.now():%Y-%m-%d %H:%M}",
        f"Image: {filename}",
        "",
        f"Predicted class: {pred_name}",
        f"Model score: {confidence:.2f}%",
        "",
        "Class probabilities:",
    ]
    lines += [f"  {n}: {p * 100:.2f}%" for n, p in zip(CLASS_NAMES, probs)]
    lines += [
        "",
        "Experimental project output. Not a medical diagnosis.",
        "Consult a qualified healthcare professional for wound assessment.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Analyzer
# ---------------------------------------------------------------------------
st.markdown(
    """
<div class="section" id="analyze">
  <div class="analyzer-head">
    <h2>Analyze a wound image</h2>
    <div class="sub" style="margin-bottom:0">Supported formats: JPG, JPEG, PNG, WEBP. Use a sharp, well-lit photo with the wound centred and filling most of the frame.</div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

uploaded = st.file_uploader(
    "Upload image",
    type=["jpg", "jpeg", "png", "webp"],
    label_visibility="collapsed",
)

if uploaded is None:
    st.markdown(
        '<div class="notice" style="background:#eaf6f7;border-color:#bfdfe4;color:#0c4a54">'
        "No image yet. Drop a wound photo in the box above to see a preview and run the analysis.</div>",
        unsafe_allow_html=True,
    )
else:
    try:
        image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")

        preview_col, info_col = st.columns([1, 1.2], gap="large")
        with preview_col:
            st.image(image, caption="Uploaded image", use_container_width=True)
        with info_col:
            st.markdown(
                f"""
<div class="meta">
  <div><span>Dimensions</span><b>{image.width} × {image.height} px</b></div>
  <div><span>Format</span><b>{uploaded.type or 'Image'}</b></div>
  <div><span>File size</span><b>{uploaded.size / 1024:.1f} KB</b></div>
</div>
""",
                unsafe_allow_html=True,
            )
            st.write("")
            run_prediction = st.button("🔎  Analyze wound image", type="primary")

        if min(image.width, image.height) < 224:
            st.markdown(
                '<div class="warn">This image is smaller than 224 px on one side and will be enlarged. '
                "Results may be less reliable. A higher-resolution photo works better.</div>",
                unsafe_allow_html=True,
            )

        if run_prediction:
            with st.spinner("Analyzing image…"):
                model = load_model()
                resized = image.resize((224, 224), Image.Resampling.LANCZOS)
                arr = np.asarray(resized, dtype=np.float32)
                arr = preprocess_input(arr)
                arr = np.expand_dims(arr, axis=0)
                probs = np.asarray(model.predict(arr, verbose=0)[0], dtype=float)

                if probs.shape[0] != len(CLASS_NAMES):
                    raise ValueError(
                        f"Model returned {len(probs)} outputs; expected {len(CLASS_NAMES)}."
                    )

                pred_idx = int(np.argmax(probs))
                confidence = float(probs[pred_idx]) * 100
                pred_name = CLASS_NAMES[pred_idx]

            st.markdown(
                f"""
<div class="result" style="background:linear-gradient(135deg,{GRADE_COLORS[pred_idx]},#073b4c 130%)">
  <div class="label">Predicted class</div>
  <div class="grade-name">{pred_name}</div>
  <div class="desc">{GRADE_INFO[pred_name]}</div>
  <div class="score">Model score {confidence:.2f}%</div>
</div>
""",
                unsafe_allow_html=True,
            )

            if confidence < LOW_CONFIDENCE:
                st.markdown(
                    '<div class="warn">The top score is low, so the model is unsure about this image. '
                    "Try a clearer, closer photo with even lighting.</div>",
                    unsafe_allow_html=True,
                )

            bars = "".join(
                f"""
<div class="bar-row">
  <div class="bar-top"><span>{name}</span><span>{float(score) * 100:.2f}%</span></div>
  <div class="bar-track"><div class="bar-fill" style="width:{float(np.clip(score, 0, 1)) * 100:.1f}%;background:{GRADE_COLORS[i]}"></div></div>
</div>"""
                for i, (name, score) in enumerate(zip(CLASS_NAMES, probs))
            )
            st.markdown("### Class probabilities")
            st.markdown(bars, unsafe_allow_html=True)
            st.caption(
                "Scores are shown as returned by the model and may not represent calibrated clinical confidence."
            )

            st.download_button(
                "⬇️  Download report (.txt)",
                data=build_report(uploaded.name, pred_name, confidence, probs),
                file_name="woundpulse_report.txt",
                mime="text/plain",
            )

            st.markdown(
                '<div class="notice"><b>Not a medical diagnosis.</b> This is an experimental project output. '
                "Please consult a qualified healthcare professional for wound assessment.</div>",
                unsafe_allow_html=True,
            )

    except Exception as exc:
        st.error(f"Unable to process this image: {exc}")
        st.caption("Check that the uploaded file is a valid image and that the trained model files are available.")

# ---------------------------------------------------------------------------
# FAQ + footer
# ---------------------------------------------------------------------------
st.markdown('<div class="section" id="faq"><h2>Questions</h2></div>', unsafe_allow_html=True)

with st.expander("Is this a medical diagnosis?"):
    st.write(
        "No. WoundPulse-Net is a research and demonstration project. Its output should never replace "
        "an examination by a doctor or wound-care specialist."
    )
with st.expander("What kind of photo works best?"):
    st.write(
        "A sharp, evenly lit photo taken from directly above the wound, with the wound centred and "
        "filling most of the frame. Avoid heavy shadows, flash glare and blur."
    )
with st.expander("Is my image stored?"):
    st.write(
        "The image is only held in memory while the app analyzes it. This demo does not save uploads to disk."
    )
with st.expander("What does the model score mean?"):
    st.write(
        "It is the highest probability the model assigned across the four grades. "
        "It is not a calibrated clinical confidence value."
    )

st.markdown(
    """
<div class="footer">
  <b>WoundPulse-Net V2</b><br>
  Diabetic foot wound image classification · Research and demonstration use only
</div>
""",
    unsafe_allow_html=True,
)
