import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="🌱"
)

st.title("🌱 Plant Disease Detector")
st.write("Upload a plant leaf image to detect its disease.")

st.divider()


# Load model and class names once (cached for speed)
@st.cache_resource(show_spinner="Loading plant disease model...")
def load_model_and_classes():
    import tensorflow as tf

    model_path = BASE_DIR / "model" / "plant_disease_model.keras"
    classes_path = BASE_DIR / "class_names.json"

    model = tf.keras.models.load_model(model_path, compile=False)
    with open(classes_path, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    if not isinstance(class_names, list) or not class_names:
        raise ValueError("class_names.json must contain a non-empty list of labels.")

    return model, class_names


try:
    model, class_names = load_model_and_classes()
except Exception as e:
    st.error(f"Could not load model or class_names.json: {e}")
    st.stop()


def format_label(label: str) -> str:
    return label.replace("___", " — ").replace("_", " ")


uploaded_file = st.file_uploader(
    "Choose a plant leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    try:
        with Image.open(uploaded_file) as img:
            image = ImageOps.exif_transpose(img).convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        st.error(f"Could not read the uploaded image: {e}")
        st.stop()

    st.image(
        image,
        caption="Uploaded Plant Leaf",
        width=350
    )

    st.success("Image uploaded successfully!")

    if st.button("🔍 Detect Disease"):
        # Preprocess image for MobileNetV2 (no /255 needed; Rescaling is inside the .keras model)
        img_resized = image.resize((224, 224), Image.Resampling.BILINEAR)
        img_array = np.array(img_resized, dtype=np.float32)
        img_batch = np.expand_dims(img_array, axis=0)

        with st.spinner("Analyzing leaf..."):
            predictions = model.predict(img_batch, verbose=0)[0]

        if len(predictions) != len(class_names):
            st.error(
                f"Model output size ({len(predictions)}) does not match "
                f"class_names.json length ({len(class_names)})."
            )
            st.stop()

        predicted_idx = int(np.argmax(predictions))
        predicted_class = format_label(class_names[predicted_idx])
        confidence = max(0.0, min(100.0, float(predictions[predicted_idx]) * 100))

        st.divider()
        st.subheader("Prediction Result")

        if "background without leaves" in predicted_class.lower():
            st.warning(
                f"**Detected:** {predicted_class} ({confidence:.2f}%)\n\n"
                "Please upload a clear photo of a plant leaf."
            )
        elif "healthy" in predicted_class.lower():
            st.success(f"**Status:** {predicted_class}\n\n**Confidence:** {confidence:.2f}%")
        else:
            st.error(f"**Detected Disease:** {predicted_class}\n\n**Confidence:** {confidence:.2f}%")

        # Top 3 predictions
        st.write("**Top 3 Predictions:**")
        top_k = min(3, len(class_names))
        top_3_indices = np.argsort(predictions)[-top_k:][::-1]
        for idx in top_3_indices:
            label = format_label(class_names[int(idx)])
            score = max(0.0, min(1.0, float(predictions[int(idx)])))
            st.write(f"{label} — **{score * 100:.2f}%**")
            st.progress(score)

        st.caption(
            "Note: Results are for educational demonstration only, not a definitive agricultural diagnosis."
        )
