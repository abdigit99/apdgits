"""
app.py — AvocaDetect · Avocado Leaf Disease Classifier
Fully self-contained: no predict.py or train.py required.

Upload to git alongside:
    avocado_model.pth
    requirements.txt

Run locally:
    streamlit run app.py

Deploy:
    Streamlit Cloud · Hugging Face Spaces · Railway · Render
    Optional env var:  MODEL_PATH=/path/to/avocado_model.pth
"""

# ─── Standard library ────────────────────────
import io
import os
import sys
import time
import logging
from pathlib import Path
from typing import Optional, Tuple

# ─── Third-party ─────────────────────────────
import numpy as np
import streamlit as st
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

# ─────────────────────────────────────────────
# CONSTANTS  (must match values used in train.py)
# ─────────────────────────────────────────────

IMG_SIZE        = 224
IMAGENET_MEAN   = [0.485, 0.456, 0.406]
IMAGENET_STD    = [0.229, 0.224, 0.225]
CLASSES         = ["Disease", "Healthy"]   # 0 → Disease, 1 → Healthy
THRESHOLD       = 0.5
DROPOUT_RATE    = 0.3
DENSE_UNITS     = 128
MAX_UPLOAD_MB   = 10
ACCEPTED_TYPES  = ["jpg", "jpeg", "png"]
CONF_WARN       = 65.0                     # low-confidence warning below this %

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# MODEL PATH  (resolves relative to app.py)
# ─────────────────────────────────────────────

def _resolve_model_path() -> Path:
    """
    Find avocado_model.pth robustly regardless of launch directory.
    Order: ENV variable → same folder as app.py → cwd
    """
    env = os.environ.get("MODEL_PATH")
    if env:
        return Path(env)
    here = Path(__file__).resolve().parent / "avocado_model.pth"
    if here.exists():
        return here
    return Path("avocado_model.pth")

MODEL_PATH = _resolve_model_path()

# ─────────────────────────────────────────────
# PAGE CONFIG  ← must be the FIRST Streamlit call
# ─────────────────────────────────────────────

st.set_page_config(
    page_title = "AvocaDetect | AI Leaf Disease Scanner",
    page_icon  = "🥑",
    layout     = "wide",
    initial_sidebar_state = "collapsed",
    menu_items = {
        "Get Help"    : "https://github.com",
        "Report a bug": "https://github.com",
        "About"       : "### AvocaDetect\nAI-powered avocado leaf disease classifier.",
    },
)

# ─────────────────────────────────────────────
# PREPROCESSING TRANSFORM  (eval — no augmentation)
# ─────────────────────────────────────────────

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# ═════════════════════════════════════════════
# INFERENCE ENGINE  (self-contained, no predict.py)
# ═════════════════════════════════════════════

def _build_model_architecture() -> nn.Module:
    """
    Recreate the exact MobileNetV2 architecture from train.py
    so the saved state_dict loads without errors.
    """
    base = models.mobilenet_v2(weights=None)
    in_features = base.classifier[1].in_features          # 1280
    base.classifier = nn.Sequential(
        nn.Dropout(p=DROPOUT_RATE),
        nn.Linear(in_features, DENSE_UNITS),
        nn.ReLU(inplace=True),
        nn.Dropout(p=DROPOUT_RATE),
        nn.Linear(DENSE_UNITS, 1),
        nn.Sigmoid(),
    )
    return base


@st.cache_resource(show_spinner=False)
def load_model() -> Optional[nn.Module]:
    """
    Load the trained model once and cache it for the app lifetime.
    Returns the model in eval mode, or None if the file is missing.
    """
    abs_path = MODEL_PATH.resolve()
    log.info("Looking for model at: %s  (exists=%s)", abs_path, abs_path.exists())

    if not abs_path.exists():
        return None

    try:
        checkpoint = torch.load(str(abs_path), map_location=DEVICE, weights_only=False)
        model = _build_model_architecture()
        model.load_state_dict(checkpoint["model_state"])
        model.to(DEVICE)
        model.eval()
        log.info(
            "Model loaded — epoch=%s  val_acc=%.4f",
            checkpoint.get("epoch", "?"),
            checkpoint.get("val_acc", float("nan")),
        )
        return model
    except Exception as exc:
        log.error("Failed to load model: %s", exc)
        return None


def _pil_to_tensor(img: Image.Image) -> torch.Tensor:
    """Convert a PIL Image to a normalised (1, 3, 224, 224) tensor."""
    return EVAL_TRANSFORM(img.convert("RGB")).unsqueeze(0)


def run_inference(img: Image.Image, model: nn.Module) -> Tuple[str, float]:
    """
    Run a single-image forward pass.

    Returns:
        (label, confidence_percent)
        label              — "Disease" or "Healthy"
        confidence_percent — float in [0.0, 100.0] for the winning class
    """
    tensor = _pil_to_tensor(img).to(DEVICE)
    with torch.no_grad():
        prob = float(model(tensor).item())          # P(Healthy)

    label      = CLASSES[int(prob >= THRESHOLD)]    # 0=Disease, 1=Healthy
    confidence = prob if prob >= THRESHOLD else (1.0 - prob)
    return label, round(confidence * 100, 2)


# ═════════════════════════════════════════════
# IMAGE VALIDATION
# ═════════════════════════════════════════════

def validate_upload(file) -> Optional[Image.Image]:
    """Return a PIL RGB Image or None (sets st.error on failure)."""
    if file is None:
        return None
    size_mb = file.size / (1024 ** 2)
    if size_mb > MAX_UPLOAD_MB:
        st.error(f"📁 File too large ({size_mb:.1f} MB). Max allowed: {MAX_UPLOAD_MB} MB.")
        return None
    try:
        raw = file.read()
        img = Image.open(io.BytesIO(raw))
        img.verify()
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        st.error("❌ Could not read the file. Please upload a valid JPG or PNG leaf photograph.")
        return None


# ═════════════════════════════════════════════
# CSS / DESIGN SYSTEM
# ═════════════════════════════════════════════

def inject_css() -> None:
    st.markdown(r"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,300&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {
        --green-900:#0d2b14; --green-800:#14401e; --green-700:#1b5428;
        --green-500:#2d8a47; --green-400:#3daa5a; --green-300:#5ecb7a;
        --green-100:#d4f5dc; --green-50:#f0fdf4;
        --red-500:#e53e3e;   --red-100:#fff5f5;
        --amber-500:#d97706; --amber-100:#fffbeb;
        --white:#ffffff; --gray-50:#f9fafb; --gray-100:#f3f4f6;
        --gray-200:#e5e7eb; --gray-400:#9ca3af; --gray-600:#4b5563; --gray-800:#1f2937;
        --font-head:'Syne',sans-serif;
        --font-body:'DM Sans',sans-serif;
        --font-mono:'JetBrains Mono',monospace;
        --radius-xl:20px; --radius-lg:14px; --radius-md:10px;
        --shadow-sm:0 1px 3px rgba(0,0,0,.08),0 1px 2px rgba(0,0,0,.05);
        --shadow-md:0 4px 16px rgba(0,0,0,.10),0 2px 6px rgba(0,0,0,.06);
    }
    *,*::before,*::after{box-sizing:border-box;}
    html,body,[class*="css"]{font-family:var(--font-body);color:var(--gray-800);background:var(--gray-50);}
    #MainMenu,footer,.stDeployButton{visibility:hidden!important;}
    header[data-testid="stHeader"]{background:transparent!important;}
    .block-container{padding-top:0!important;padding-bottom:3rem!important;max-width:1100px!important;}

    /* ── Hero ── */
    .hero{background:linear-gradient(135deg,var(--green-900) 0%,var(--green-700) 55%,var(--green-500) 100%);
          border-radius:0 0 var(--radius-xl) var(--radius-xl);padding:3.5rem 3rem 3rem;
          margin:-1rem -1rem 2.5rem -1rem;position:relative;overflow:hidden;}
    .hero::before{content:'';position:absolute;inset:0;
        background:url("data:image/svg+xml,%3Csvg width='60' height='60' viewBox='0 0 60 60' xmlns='http://www.w3.org/2000/svg'%3E%3Cg fill='none' fill-rule='evenodd'%3E%3Cg fill='%23ffffff' fill-opacity='0.03'%3E%3Cpath d='M36 34v-4h-2v4h-4v2h4v4h2v-4h4v-2h-4zm0-30V0h-2v4h-4v2h4v4h2V6h4V4h-4zM6 34v-4H4v4H0v2h4v4h2v-4h4v-2H6zM6 4V0H4v4H0v2h4v4h2V6h4V4H6z'/%3E%3C/g%3E%3C/g%3E%3C/svg%3E") repeat;}
    .hero-badge{display:inline-flex;align-items:center;gap:.4rem;background:rgba(255,255,255,.12);
        backdrop-filter:blur(8px);border:1px solid rgba(255,255,255,.2);border-radius:100px;
        padding:.3rem .9rem;font-family:var(--font-mono);font-size:.72rem;
        color:var(--green-100);margin-bottom:1rem;letter-spacing:.05em;}
    .hero-badge .dot{width:6px;height:6px;border-radius:50%;background:var(--green-300);
        animation:pulse-dot 2s ease-in-out infinite;}
    @keyframes pulse-dot{0%,100%{opacity:1;transform:scale(1);}50%{opacity:.5;transform:scale(.75);}}
    .hero h1{font-family:var(--font-head);font-size:clamp(2rem,4vw,3.2rem);font-weight:800;
        color:var(--white);line-height:1.1;margin:0 0 .75rem 0;letter-spacing:-.01em;}
    .hero h1 span{color:var(--green-300);}
    .hero p{font-size:1.05rem;color:rgba(255,255,255,.75);max-width:520px;line-height:1.65;margin:0;font-weight:300;}
    .hero-stats{display:flex;gap:2rem;margin-top:2rem;padding-top:1.5rem;border-top:1px solid rgba(255,255,255,.12);}
    .hero-stat-val{font-family:var(--font-head);font-size:1.5rem;font-weight:700;color:var(--white);}
    .hero-stat-lbl{font-size:.78rem;color:rgba(255,255,255,.55);margin-top:.15rem;
        font-weight:300;letter-spacing:.03em;text-transform:uppercase;}

    /* ── Panels ── */
    .upload-panel,.result-panel{background:var(--white);border-radius:var(--radius-xl);
        padding:2rem;box-shadow:var(--shadow-sm);border:1px solid var(--gray-200);height:100%;}
    .result-panel{display:flex;flex-direction:column;}
    .panel-title{font-family:var(--font-head);font-size:1.1rem;font-weight:700;
        color:var(--gray-800);margin:0 0 1.25rem 0;display:flex;align-items:center;gap:.5rem;}
    .panel-title .step-badge{width:24px;height:24px;border-radius:50%;background:var(--green-900);
        color:var(--white);font-size:.7rem;font-family:var(--font-mono);
        display:flex;align-items:center;justify-content:center;flex-shrink:0;}

    /* ── Uploader ── */
    [data-testid="stFileUploader"] section{background:var(--green-50)!important;
        border:2px dashed var(--green-400)!important;border-radius:var(--radius-lg)!important;
        padding:2rem 1rem!important;transition:border-color .2s,background .2s;}
    [data-testid="stFileUploader"] section:hover{border-color:var(--green-500)!important;background:#e8f9ee!important;}
    [data-testid="stFileUploader"] section p{color:var(--gray-600)!important;}
    [data-testid="stImage"] img{border-radius:var(--radius-lg)!important;
        box-shadow:var(--shadow-md)!important;width:100%!important;object-fit:cover!important;}

    /* ── Verdict cards ── */
    .verdict-disease,.verdict-healthy{border-radius:var(--radius-lg);padding:1.6rem;margin:1rem 0;
        position:relative;overflow:hidden;}
    .verdict-disease{background:var(--red-100);border:1.5px solid #fecaca;}
    .verdict-healthy{background:var(--green-50);border:1.5px solid var(--green-100);}
    .verdict-disease::before{content:'⚠';position:absolute;right:1.2rem;top:1rem;
        font-size:3.5rem;opacity:.08;line-height:1;}
    .verdict-healthy::before{content:'✓';position:absolute;right:1.2rem;top:.8rem;
        font-size:3.5rem;opacity:.08;line-height:1;font-family:var(--font-head);}
    .verdict-label{font-family:var(--font-head);font-size:2rem;font-weight:800;line-height:1;margin:0 0 .3rem 0;}
    .verdict-disease .verdict-label{color:var(--red-500);}
    .verdict-healthy .verdict-label{color:var(--green-700);}
    .verdict-conf{font-family:var(--font-mono);font-size:.85rem;opacity:.65;}

    /* ── Confidence bar ── */
    .conf-bar-wrap{margin:1.2rem 0 .4rem;}
    .conf-bar-label{font-size:.78rem;font-weight:500;color:var(--gray-600);margin-bottom:.4rem;
        display:flex;justify-content:space-between;}
    .conf-bar-track{height:8px;background:var(--gray-100);border-radius:100px;overflow:hidden;}
    .conf-bar-fill{height:100%;border-radius:100px;transition:width .8s cubic-bezier(.22,1,.36,1);}
    .conf-bar-fill-disease{background:linear-gradient(90deg,#fc8181,var(--red-500));}
    .conf-bar-fill-healthy{background:linear-gradient(90deg,var(--green-300),var(--green-500));}

    /* ── Low-confidence ── */
    .caution-box{background:var(--amber-100);border:1px solid #fde68a;
        border-left:4px solid var(--amber-500);border-radius:var(--radius-md);
        padding:.8rem 1rem;font-size:.82rem;color:#78350f;margin-top:.75rem;line-height:1.55;}

    /* ── Metrics row ── */
    .metrics-row{display:grid;grid-template-columns:repeat(3,1fr);gap:.75rem;margin-top:1.2rem;}
    .metric-chip{background:var(--gray-50);border:1px solid var(--gray-200);
        border-radius:var(--radius-md);padding:.75rem;text-align:center;}
    .metric-chip-val{font-family:var(--font-head);font-size:1.1rem;font-weight:700;color:var(--green-700);}
    .metric-chip-lbl{font-size:.7rem;color:var(--gray-400);margin-top:.15rem;
        letter-spacing:.03em;text-transform:uppercase;}

    /* ── Info cards ── */
    .info-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:1rem;margin-top:2rem;}
    .info-card{background:var(--white);border:1px solid var(--gray-200);border-radius:var(--radius-lg);
        padding:1.25rem 1.4rem;box-shadow:var(--shadow-sm);transition:transform .2s,box-shadow .2s;}
    .info-card:hover{transform:translateY(-2px);box-shadow:var(--shadow-md);}
    .info-card-icon{font-size:1.5rem;margin-bottom:.5rem;line-height:1;}
    .info-card-title{font-family:var(--font-head);font-size:.85rem;font-weight:700;color:var(--gray-800);margin-bottom:.3rem;}
    .info-card-body{font-size:.78rem;color:var(--gray-600);line-height:1.55;}

    /* ── Expander ── */
    [data-testid="stExpander"]{background:var(--white)!important;border:1px solid var(--gray-200)!important;
        border-radius:var(--radius-lg)!important;box-shadow:none!important;margin-top:1.5rem!important;}
    [data-testid="stExpander"] summary{font-family:var(--font-head)!important;
        font-size:.9rem!important;font-weight:600!important;color:var(--gray-600)!important;}

    /* ── Footer ── */
    .app-footer{text-align:center;font-size:.75rem;color:var(--gray-400);
        margin-top:3rem;padding-top:1.5rem;border-top:1px solid var(--gray-200);}
    .app-footer a{color:var(--green-500);text-decoration:none;}

    @media(max-width:768px){
        .hero{padding:2rem 1.5rem 1.8rem;border-radius:0 0 16px 16px;}
        .hero-stats{gap:1.2rem;flex-wrap:wrap;}
        .info-grid{grid-template-columns:1fr 1fr;}
        .metrics-row{grid-template-columns:1fr 1fr 1fr;}
        .block-container{padding-left:.75rem!important;padding-right:.75rem!important;}
    }
    </style>
    """, unsafe_allow_html=True)


# ═════════════════════════════════════════════
# UI COMPONENTS
# ═════════════════════════════════════════════

def render_hero() -> None:
    st.markdown("""
    <div class="hero">
        <div class="hero-badge"><span class="dot"></span>AI-Powered · MobileNetV2 · Binary Classification</div>
        <h1>Avoca<span>Detect</span></h1>
        <p>Upload an avocado leaf photograph and our deep learning model will instantly
        analyse it for signs of disease — giving you a prediction with confidence score.</p>
        <div class="hero-stats">
            <div><div class="hero-stat-val">224px</div><div class="hero-stat-lbl">Input Resolution</div></div>
            <div><div class="hero-stat-val">MobileNetV2</div><div class="hero-stat-lbl">Backbone</div></div>
            <div><div class="hero-stat-val">2</div><div class="hero-stat-lbl">Classes</div></div>
            <div><div class="hero-stat-val">ImageNet</div><div class="hero-stat-lbl">Pretrained</div></div>
        </div>
    </div>""", unsafe_allow_html=True)


def render_model_missing() -> None:
    resolved = MODEL_PATH.resolve()
    st.error(
        "**🚫 Model checkpoint not found.**\n\n"
        f"Looking for: `{resolved}`\n\n"
        "**Fix:** Make sure `avocado_model.pth` is in the **same folder as `app.py`**.\n\n"
        "Steps:\n"
        "1. Run `python train.py` to train and save the model\n"
        "2. Confirm `avocado_model.pth` appears next to `app.py`\n"
        "3. Restart with `streamlit run app.py`"
    )
    st.stop()


def render_result(label: str, confidence: float, inference_ms: float) -> None:
    is_disease  = label == "Disease"
    verdict_cls = "verdict-disease" if is_disease else "verdict-healthy"
    icon        = "🔴" if is_disease else "🟢"
    fill_cls    = "conf-bar-fill-disease" if is_disease else "conf-bar-fill-healthy"
    raw_prob    = (confidence / 100.0) if not is_disease else (1.0 - confidence / 100.0)

    st.markdown(f"""
    <div class="{verdict_cls}">
        <div class="verdict-label">{icon} {label}</div>
        <div class="verdict-conf">Model prediction · {confidence:.1f}% confidence</div>
    </div>
    <div class="conf-bar-wrap">
        <div class="conf-bar-label">
            <span>Confidence Score</span>
            <span style="font-family:var(--font-mono);font-size:.8rem;">{confidence:.2f}%</span>
        </div>
        <div class="conf-bar-track">
            <div class="conf-bar-fill {fill_cls}" style="width:{int(confidence)}%;"></div>
        </div>
    </div>""", unsafe_allow_html=True)

    if confidence < CONF_WARN:
        st.markdown(f"""
        <div class="caution-box">
            ⚠️ <strong>Low confidence ({confidence:.1f}%).</strong>
            Result may be unreliable. Use a sharp, well-lit close-up of a single leaf
            against a plain background for best accuracy.
        </div>""", unsafe_allow_html=True)

    st.markdown(f"""
    <div class="metrics-row">
        <div class="metric-chip">
            <div class="metric-chip-val">{confidence:.1f}%</div>
            <div class="metric-chip-lbl">Confidence</div>
        </div>
        <div class="metric-chip">
            <div class="metric-chip-val">{inference_ms:.0f}ms</div>
            <div class="metric-chip-lbl">Inference</div>
        </div>
        <div class="metric-chip">
            <div class="metric-chip-val">{raw_prob:.3f}</div>
            <div class="metric-chip-lbl">P(Healthy)</div>
        </div>
    </div>""", unsafe_allow_html=True)


def render_tech_expander(label: str, confidence: float) -> None:
    is_disease = label == "Disease"
    raw_prob   = (confidence / 100.0) if not is_disease else (1.0 - confidence / 100.0)
    with st.expander("🔍  Technical Details"):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"""
| Parameter | Value |
|---|---|
| Raw sigmoid P(Healthy) | `{raw_prob:.4f}` |
| Decision threshold | `0.5000` |
| Predicted index | `{'1' if not is_disease else '0'}` |
| Predicted class | `{label}` |
| Confidence | `{confidence:.2f}%` |
""")
        with c2:
            st.markdown(f"""
| Model Info | Value |
|---|---|
| Backbone | `MobileNetV2` |
| Input size | `224 × 224 × 3` |
| Normalisation | `ImageNet µ/σ` |
| Output activation | `Sigmoid` |
| Checkpoint | `{MODEL_PATH.name}` |
""")
        st.caption(
            "The sigmoid output represents P(Healthy). "
            "Values ≥ 0.5 → Healthy, values < 0.5 → Disease. "
            "Confidence is always expressed for the winning class."
        )


def render_info_cards() -> None:
    st.markdown("""
    <div class="info-grid">
        <div class="info-card">
            <div class="info-card-icon">🧠</div>
            <div class="info-card-title">Transfer Learning</div>
            <div class="info-card-body">MobileNetV2 pretrained on ImageNet.
            Only the custom classification head is trained on avocado leaf data.</div>
        </div>
        <div class="info-card">
            <div class="info-card-icon">🌿</div>
            <div class="info-card-title">Binary Classification</div>
            <div class="info-card-body">Two classes — <strong>Disease</strong> and
            <strong>Healthy</strong> — using sigmoid output with 0.5 decision threshold.</div>
        </div>
        <div class="info-card">
            <div class="info-card-icon">🔬</div>
            <div class="info-card-title">Data Augmentation</div>
            <div class="info-card-body">Training uses rotation, zoom, flipping and
            brightness jitter to improve generalisation on real field photographs.</div>
        </div>
    </div>""", unsafe_allow_html=True)


def render_footer() -> None:
    st.markdown("""
    <div class="app-footer">
        AvocaDetect · Built with PyTorch &amp; Streamlit ·
        For research &amp; educational use only ·
        Consult a certified agronomist for a definitive diagnosis
    </div>""", unsafe_allow_html=True)


# ═════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════

def main() -> None:
    inject_css()
    render_hero()

    # Load model (cached)
    with st.spinner("Initialising model…"):
        model = load_model()
    if model is None:
        render_model_missing()

    # Two-column layout
    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown('<div class="upload-panel">', unsafe_allow_html=True)
        st.markdown("""
        <div class="panel-title">
            <span class="step-badge">1</span>Upload Leaf Image
        </div>""", unsafe_allow_html=True)

        uploaded = st.file_uploader(
            label            = "Drop your image here",
            type             = ACCEPTED_TYPES,
            label_visibility = "collapsed",
        )
        st.caption("📎 JPG · PNG accepted  ·  Max 10 MB  ·  Close-up leaf photos work best")

        img = validate_upload(uploaded)
        if img is not None:
            st.markdown("<br>", unsafe_allow_html=True)
            w, h = img.size
            st.image(img, caption=f"Uploaded image  ·  {w} × {h} px", use_column_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="result-panel">', unsafe_allow_html=True)
        st.markdown("""
        <div class="panel-title">
            <span class="step-badge">2</span>Analysis Result
        </div>""", unsafe_allow_html=True)

        if img is None:
            st.markdown("""
            <div style="text-align:center;padding:3rem 1rem;color:var(--gray-400);">
                <div style="font-size:3.5rem;margin-bottom:1rem;">🌿</div>
                <div style="font-family:var(--font-head);font-size:1rem;font-weight:600;
                    margin-bottom:.5rem;color:var(--gray-600);">Awaiting your image</div>
                <div style="font-size:.85rem;line-height:1.6;">
                    Upload an avocado leaf photograph on the left
                    and the AI will analyse it here instantly.
                </div>
            </div>""", unsafe_allow_html=True)
        else:
            with st.spinner("🔬 Scanning leaf…"):
                try:
                    t0 = time.perf_counter()
                    label, confidence = run_inference(img, model)
                    inference_ms = (time.perf_counter() - t0) * 1000
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")
                    log.error("Inference error: %s", exc, exc_info=True)
                    st.stop()

            render_result(label, confidence, inference_ms)

        st.markdown('</div>', unsafe_allow_html=True)

    # Bottom sections — only shown after a prediction
    if img is not None:
        render_tech_expander(label, confidence)

    render_info_cards()
    render_footer()


if __name__ == "__main__":
    main()
