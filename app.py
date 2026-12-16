import html
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="FloraGuard AI • Plant Disease Detector",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
            max-width: 1180px;
        }

        /* Hero banner */
        .hero-card {
            background: linear-gradient(135deg, #0F3D26 0%, #1B6B40 58%, #24824E 100%);
            color: #FFFFFF;
            padding: 1.6rem 1.85rem;
            border-radius: 16px;
            margin-bottom: 1.4rem;
            box-shadow: 0 10px 28px rgba(15, 61, 38, 0.14);
        }
        .hero-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.25);
            color: #E8F8EE;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.65rem;
        }
        .hero-title {
            font-size: 1.95rem;
            font-weight: 700;
            line-height: 1.2;
            margin: 0 0 0.45rem 0;
            color: #FFFFFF;
        }
        .hero-subtitle {
            font-size: 0.98rem;
            line-height: 1.5;
            margin: 0;
            color: rgba(255, 255, 255, 0.88);
            max-width: 720px;
        }

        /* Section cards */
        .panel-header {
            font-size: 0.82rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #466354;
            margin-bottom: 0.65rem;
        }

        /* Metadata pills */
        .meta-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-top: 0.65rem;
            margin-bottom: 0.85rem;
        }
        .meta-pill {
            background: #EBF2EE;
            color: #1C3D2C;
            border: 1px solid #D3E3DA;
            border-radius: 8px;
            padding: 0.3rem 0.65rem;
            font-size: 0.8rem;
            font-weight: 500;
            font-variant-numeric: tabular-nums;
        }

        /* Diagnosis status banners */
        .status-card {
            border-radius: 14px;
            padding: 1.2rem 1.35rem;
            margin-bottom: 1rem;
            border: 1px solid transparent;
        }
        .status-healthy {
            background: #ECFDF3;
            border-color: #ABEFC6;
            color: #065F46;
        }
        .status-disease {
            background: #FEF3F2;
            border-color: #FECDCA;
            color: #912018;
        }
        .status-warning {
            background: #FFFAEB;
            border-color: #FEDF89;
            color: #93370D;
        }
        .status-pill {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            margin-bottom: 0.5rem;
        }
        .pill-healthy { background: #D1FADF; color: #05603A; }
        .pill-disease { background: #FEE4E2; color: #B42318; }
        .pill-warning { background: #FEF0C7; color: #B54708; }
        .status-headline {
            font-size: 1.35rem;
            font-weight: 700;
            margin: 0.1rem 0 0.25rem 0;
            line-height: 1.25;
        }
        .status-desc {
            font-size: 0.9rem;
            margin: 0;
            opacity: 0.92;
        }

        /* KPI cards */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #DCE8E1;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            box-shadow: 0 1px 3px rgba(18, 38, 28, 0.04);
        }
        .kpi-label {
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #5A7566;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.15rem;
            font-weight: 700;
            color: #12261C;
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        /* Empty state */
        .empty-state {
            background: #FFFFFF;
            border: 1.5px dashed #C7DBD0;
            border-radius: 14px;
            padding: 2.2rem 1.5rem;
            text-align: center;
            color: #496656;
        }
        .empty-icon {
            font-size: 2.2rem;
            margin-bottom: 0.5rem;
        }
        .empty-title {
            font-size: 1.08rem;
            font-weight: 600;
            color: #163324;
            margin-bottom: 0.35rem;
        }
        .empty-text {
            font-size: 0.9rem;
            max-width: 400px;
            margin: 0 auto;
            line-height: 1.5;
        }

        /* Top prediction row */
        .rank-row {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            margin-top: 0.45rem;
            margin-bottom: 0.15rem;
            font-size: 0.92rem;
        }
        .rank-label {
            font-weight: 600;
            color: #173224;
        }
        .rank-score {
            font-weight: 700;
            color: #1B7A43;
            font-variant-numeric: tabular-nums;
        }

        /* Crop tags in sidebar */
        .crop-tags {
            display: flex;
            flex-wrap: wrap;
            gap: 0.35rem;
            margin-top: 0.35rem;
        }
        .crop-tag {
            background: #FFFFFF;
            border: 1px solid #CFE0D6;
            color: #1B432E;
            border-radius: 6px;
            padding: 0.18rem 0.5rem;
            font-size: 0.78rem;
            font-weight: 500;
        }

        /* Primary action button polish */
        div.stButton > button[kind="primary"] {
            border-radius: 10px;
            font-weight: 600;
            padding: 0.6rem 1.2rem;
        }

        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading plant pathology model...")
def load_model_and_classes() -> tuple[Any, list[str]]:
    import keras

    model_path = BASE_DIR / "model" / "plant_disease_model.keras"
    classes_path = BASE_DIR / "class_names.json"

    model = keras.saving.load_model(model_path, compile=False)
    with open(classes_path, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    if not isinstance(class_names, list) or not class_names:
        raise ValueError("class_names.json must contain a non-empty list of labels.")

    return model, [str(name) for name in class_names]


def format_label(label: str) -> str:
    return label.replace("___", " — ").replace("_", " ")


def parse_label(label: str) -> tuple[str, str]:
    if "___" in label:
        crop, condition = label.split("___", 1)
        return crop.replace("_", " ").replace(",", ", ").replace("  ", " ").strip(), condition.replace("_", " ").strip()
    cleaned = label.replace("_", " ").strip()
    return cleaned, cleaned


def extract_supported_crops(class_names: list[str]) -> list[str]:
    crops: set[str] = set()
    for name in class_names:
        if "background_without_leaves" in name.lower():
            continue
        crop, _ = parse_label(name)
        crops.add(crop)
    return sorted(crops)


def load_uploaded_image(uploaded_file: Any) -> Image.Image:
    with Image.open(uploaded_file) as img:
        transposed = ImageOps.exif_transpose(img)
        return (transposed if transposed is not None else img).convert("RGB")


def predict_leaf(
    model: Any, image: Image.Image, class_names: list[str]
) -> dict[str, Any]:
    start = time.perf_counter()
    # Rescaling is built into the .keras MobileNetV2 graph (no /255 needed)
    img_resized = image.resize((224, 224), Image.Resampling.BILINEAR)
    img_array = np.array(img_resized, dtype=np.float32)
    img_batch = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_batch, verbose=0)[0]
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    if len(predictions) != len(class_names):
        raise ValueError(
            f"Model output size ({len(predictions)}) does not match "
            f"class_names.json length ({len(class_names)})."
        )

    top_k = min(3, len(class_names))
    top_indices = np.argsort(predictions)[-top_k:][::-1]
    top_predictions = []
    for idx in top_indices:
        raw_label = class_names[int(idx)]
        score = max(0.0, min(1.0, float(predictions[int(idx)])))
        crop, condition = parse_label(raw_label)
        top_predictions.append(
            {
                "raw_label": raw_label,
                "display_label": format_label(raw_label),
                "crop": crop,
                "condition": condition,
                "score": score,
                "confidence_pct": round(score * 100.0, 2),
            }
        )

    return {
        "primary": top_predictions[0],
        "top_predictions": top_predictions,
        "inference_ms": round(elapsed_ms, 1),
    }


def confidence_tier(confidence_pct: float) -> str:
    if confidence_pct >= 85.0:
        return "High confidence"
    if confidence_pct >= 60.0:
        return "Moderate confidence"
    return "Low confidence"


def render_sidebar(class_names: list[str]) -> None:
    crops = extract_supported_crops(class_names)
    with st.sidebar:
        st.markdown("### 🌿 Model Specifications")
        col_a, col_b = st.columns(2)
        col_a.metric("Classes", len(class_names))
        col_b.metric("Crops", len(crops))
        st.caption("Architecture: MobileNetV2 (`224×224` RGB)")

        with st.expander(f"Supported Crops ({len(crops)})", expanded=False):
            tags_html = "".join(
                f'<span class="crop-tag">{html.escape(crop)}</span>' for crop in crops
            )
            st.markdown(f'<div class="crop-tags">{tags_html}</div>', unsafe_allow_html=True)

        st.markdown("### 📸 Capture Guidelines")
        st.markdown(
            "- Center a **single leaf** in sharp focus\n"
            "- Use **even natural lighting** without harsh glare\n"
            "- Prefer a **plain, uncluttered background**\n"
            "- Supported formats: `JPG`, `JPEG`, `PNG`"
        )

        st.divider()
        st.caption(
            "Disclaimer: Predictions are generated by a machine learning model for "
            "educational and screening demonstration purposes only, not a substitute "
            "for professional agronomic diagnosis."
        )


def render_empty_diagnosis() -> None:
    st.markdown(
        """
        <div class="empty-state">
            <div class="empty-icon">🔬</div>
            <div class="empty-title">Ready for Leaf Analysis</div>
            <div class="empty-text">
                Upload a plant leaf photo on the left and click <strong>Analyze Leaf</strong>
                to view the primary diagnosis, confidence metrics, and top-3 differential scores.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_diagnosis_report(result: dict[str, Any], filename: str) -> None:
    primary = result["primary"]
    display_label = primary["display_label"]
    crop = primary["crop"]
    condition = primary["condition"]
    conf_pct = primary["confidence_pct"]
    inference_ms = result["inference_ms"]
    tier = confidence_tier(conf_pct)

    is_background = "background without leaves" in display_label.lower()
    is_healthy = "healthy" in display_label.lower()

    if is_background:
        card_cls, pill_cls, pill_text = "status-warning", "pill-warning", "No Leaf Detected"
        headline = "Background Without Leaves"
        desc = "No plant foliage was clearly detected. Please upload a closer, centered photo of a leaf."
        subject_value = "Non-leaf"
    elif is_healthy:
        card_cls, pill_cls, pill_text = "status-healthy", "pill-healthy", "Healthy Foliage"
        headline = f"{crop} — Healthy"
        desc = "No visible disease symptoms identified in the uploaded sample."
        subject_value = crop
    else:
        card_cls, pill_cls, pill_text = "status-disease", "pill-disease", "Disease Detected"
        headline = f"{crop} — {condition}"
        desc = "Potential foliar pathology identified. Review differential predictions below."
        subject_value = crop

    st.markdown(
        f"""
        <div class="status-card {card_cls}">
            <span class="status-pill {pill_cls}">{html.escape(pill_text)}</span>
            <div class="status-headline">{html.escape(headline)}</div>
            <p class="status-desc">{html.escape(desc)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Plant Subject</div>'
            f'<div class="kpi-value" title="{html.escape(subject_value)}">{html.escape(subject_value)}</div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Confidence ({html.escape(tier)})</div>'
            f'<div class="kpi-value">{conf_pct:.2f}%</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Inference Time</div>'
            f'<div class="kpi-value">{inference_ms:.0f} ms</div></div>',
            unsafe_allow_html=True,
        )

    if conf_pct < 60.0 and not is_background:
        st.info(
            "Confidence is below 60%. For a clearer reading, retake the photo in bright, "
            "indirect light with the leaf filling most of the frame."
        )

    st.markdown("")
    st.markdown('<div class="panel-header">Top-3 Differential Predictions</div>', unsafe_allow_html=True)

    for rank, item in enumerate(result["top_predictions"], start=1):
        label_html = html.escape(item["display_label"])
        pct_text = f"{item['confidence_pct']:.2f}%"
        st.markdown(
            f'<div class="rank-row">'
            f'<span class="rank-label">#{rank} &nbsp;{label_html}</span>'
            f'<span class="rank-score">{pct_text}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )
        st.progress(item["score"])

    report_payload = {
        "file": filename,
        "prediction": primary["display_label"],
        "crop": primary["crop"],
        "condition": primary["condition"],
        "confidence_percent": conf_pct,
        "confidence_tier": tier,
        "inference_ms": inference_ms,
        "top_3": [
            {
                "label": item["display_label"],
                "confidence_percent": item["confidence_pct"],
            }
            for item in result["top_predictions"]
        ],
    }
    st.download_button(
        label="⬇ Export Diagnostic Report (JSON)",
        data=json.dumps(report_payload, indent=2),
        file_name=f"{Path(filename).stem}_diagnosis.json",
        mime="application/json",
        width="stretch",
    )


def main() -> None:
    inject_custom_styles()

    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">AI Plant Pathology • MobileNetV2</div>
            <h1 class="hero-title">🌱 FloraGuard Plant Disease Detector</h1>
            <p class="hero-subtitle">
                Upload a high-resolution leaf photograph for instant automated disease screening
                across 39 plant health and pathology classes.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        model, class_names = load_model_and_classes()
    except Exception as e:
        st.error(f"Could not initialize model or class labels: {e}")
        st.stop()

    render_sidebar(class_names)

    left_col, right_col = st.columns([1.0, 1.15], gap="large")

    with left_col:
        st.markdown('<div class="panel-header">1. Leaf Image Input</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Upload a plant leaf image",
            type=["jpg", "jpeg", "png"],
            help="Choose a clear JPG or PNG image of a single plant leaf.",
            label_visibility="collapsed",
        )

        if uploaded_file is not None:
            file_key = f"{uploaded_file.name}:{uploaded_file.size}"
            if st.session_state.get("last_file_key") != file_key:
                st.session_state["last_file_key"] = file_key
                st.session_state.pop("last_result", None)

            try:
                image = load_uploaded_image(uploaded_file)
            except (UnidentifiedImageError, OSError) as e:
                st.error(f"Could not read the uploaded image: {e}")
                st.stop()

            st.image(image, caption=uploaded_file.name, width="stretch")
            width, height = image.size
            size_kb = uploaded_file.size / 1024.0
            st.markdown(
                f"""
                <div class="meta-row">
                    <span class="meta-pill">📐 {width} × {height} px</span>
                    <span class="meta-pill">📄 {size_kb:.1f} KB</span>
                    <span class="meta-pill">🎨 RGB</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if st.button("🔍 Analyze Leaf", type="primary", width="stretch"):
                with st.spinner("Running leaf diagnostics..."):
                    try:
                        st.session_state["last_result"] = predict_leaf(model, image, class_names)
                    except Exception as e:
                        st.error(f"Inference failed: {e}")
        else:
            st.session_state.pop("last_file_key", None)
            st.session_state.pop("last_result", None)
            st.caption("Supported formats: JPG, JPEG, PNG • Processed locally in memory.")

    with right_col:
        st.markdown('<div class="panel-header">2. Diagnostic Report</div>', unsafe_allow_html=True)
        result = st.session_state.get("last_result")
        if uploaded_file is not None and result is not None:
            render_diagnosis_report(result, uploaded_file.name)
        else:
            render_empty_diagnosis()


if __name__ == "__main__":
    main()
