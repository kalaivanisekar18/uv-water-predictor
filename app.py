import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(page_title="UV Water Quality Predictor", layout="centered")
st.title("UV Water Quality Predictor")
st.write("UV கிராஃப் படத்தை அப்லோட் செய்து pH, TDS, EC மதிப்புகளைக் கணிக்கவும்.")

@st.cache_resource
def load_model_and_stats():
    model = tf.keras.models.load_model("uv_model.keras")
    stats = np.load("uv_norm_stats.npz")
    return model, stats["y_mean"], stats["y_std"]

model, y_mean, y_std = load_model_and_stats()

uploaded_file = st.file_uploader("UV கிராஃப் படத்தைத் தேர்ந்தெடுக்கவும்", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded UV Graph", use_container_width=True)

    resized = img.resize((128, 128))
    x = np.expand_dims(np.asarray(resized, dtype=np.float32) / 255.0, axis=0)

    pred_norm = model.predict(x, verbose=0)[0]
    pred = pred_norm * y_std + y_mean

    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted pH", f"{pred[0]:.2f}")
    col2.metric("Predicted TDS (mg/L)", f"{pred[1]:.1f}")
    col3.metric("Predicted EC (µS/cm)", f"{pred[2]:.1f}")