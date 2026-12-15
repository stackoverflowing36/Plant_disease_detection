import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="🌱"
)

# Load model and class names once (cached for speed)
@st.cache_resource
def load_model_and_classes():
    model = tf.keras.models.load_model(
        BASE_DIR / "model" / "plant_disease_model.keras"
    )
    with open(BASE_DIR / "class_names.json", "r", encoding="utf-8") as f:
        class_names = json.load(f)
    return model, class_names

try:
    model, class_names = load_model_and_classes()
except Exception as e:
    st.error(f"Could not load model or class_names.json: {e}")
    st.stop()

def format_label(label):
    return label.replace("___", " — ").replace("_", " ")

st.title("🌱 Plant Disease Detector")
st.write("Upload a plant leaf image to detect its disease.")

st.divider()

uploaded_file = st.file_uploader(
    "Choose a plant leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Plant Leaf",
        width=350
    )

    st.success("Image uploaded successfully!")

    if st.button("🔍 Detect Disease"):
        # Preprocess image for MobileNetV2 (no /255 needed; Rescaling is inside the .keras model)
        img_resized = image.resize((224, 224))
        img_array = np.array(img_resized, dtype=np.float32)
        img_batch = np.expand_dims(img_array, axis=0)

        with st.spinner("Analyzing leaf..."):
            predictions = model.predict(img_batch, verbose=0)[0]

        predicted_idx = int(np.argmax(predictions))
        predicted_class = format_label(class_names[predicted_idx])
        confidence = float(predictions[predicted_idx]) * 100

        st.divider()
        st.subheader("Prediction Result")

        if "background without leaves" in predicted_class.lower():
            st.warning(f"**Detected:** {predicted_class} ({confidence:.2f}%)\n\nPlease upload a clear photo of a plant leaf.")
        elif "healthy" in predicted_class.lower():
            st.success(f"**Status:** {predicted_class}\n\n**Confidence:** {confidence:.2f}%")
        else:
            st.error(f"**Detected Disease:** {predicted_class}\n\n**Confidence:** {confidence:.2f}%")

        # Top 3 predictions
        st.write("**Top 3 Predictions:**")
        top_3_indices = np.argsort(predictions)[-3:][::-1]
        for idx in top_3_indices:
            label = format_label(class_names[idx])
            score = float(predictions[idx])
            st.write(f"{label} — **{score * 100:.2f}%**")
            st.progress(score)

        st.caption("Note: Results are for educational demonstration only, not a definitive agricultural diagnosis.")