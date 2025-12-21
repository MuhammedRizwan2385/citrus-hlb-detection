import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import base64
import os
import requests

# -------------------------------------------------
# Page Config
# -------------------------------------------------
st.set_page_config(
    page_title="Citrus HLB Detection",
    page_icon="🍊",
    layout="wide"
)

# -------------------------------------------------
# Model Download Config
# -------------------------------------------------
MODEL_PATH = "hlb_mobilenet_finetuned.h5"
MODEL_URL = "https://huggingface.co/sandra0sabu/citrus-hlb-mobilenet/blob/main/hlb_mobilenet_finetuned.h5"  # 🔴 replace this

def download_model():
    if not os.path.exists(MODEL_PATH):
        with st.spinner("🔄 Downloading AI model… Please wait (first run only)"):
            response = requests.get(MODEL_URL, stream=True)
            response.raise_for_status()
            with open(MODEL_PATH, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)

# -------------------------------------------------
# Load Background Image
# -------------------------------------------------
def load_bg(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

bg_image = load_bg("assets/citrus_bg.jpg")

# -------------------------------------------------
# Custom CSS (Background + Glass + Button)
# -------------------------------------------------
st.markdown(f"""
<style>
.stApp {{
    background:
        linear-gradient(rgba(0,0,0,0.55), rgba(0,0,0,0.75)),
        url("data:image/jpg;base64,{bg_image}");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
    color: #f8fafc;
}}

.glass {{
    margin: 6vh auto;
    max-width: 900px;
    padding: 3rem;
    border-radius: 30px;
    background: rgba(15, 23, 42, 0.78);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid rgba(255, 255, 255, 0.2);
    box-shadow: 0 40px 80px rgba(0,0,0,0.7);
}}

.nav {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 2.8rem;
}}

.logo {{
    font-size: 1.25rem;
    font-weight: 800;
    letter-spacing: 1px;
}}

.menu {{
    display: flex;
    gap: 14px;
}}

.cta-contact {{
    display: inline-block;
    padding: 12px 30px;
    border-radius: 999px;
    font-weight: 600;
    font-size: 0.95rem;
    text-decoration: none;
    cursor: pointer;
    transition: all 0.35s ease;
    background: rgba(255, 255, 255, 0.08);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 183, 3, 0.65);
    color: #ffb703;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
}}

.cta-contact:hover {{
    background: linear-gradient(135deg, #ffb703, #fb8500);
    color: #ffffff;
    box-shadow: 0 14px 40px rgba(251, 133, 0, 0.55);
    transform: translateY(-2px);
}}

.hero-title {{
    font-size: 2.8rem;
    font-weight: 800;
    margin-bottom: 0.6rem;
}}

.hero-sub {{
    color: #e5e7eb;
    max-width: 520px;
    margin-bottom: 2.2rem;
}}

.success {{
    background: linear-gradient(135deg, #14532d, #166534);
    padding: 1.2rem;
    border-radius: 16px;
    color: #dcfce7;
    font-weight: 600;
    margin-top: 1.2rem;
}}

.danger {{
    background: linear-gradient(135deg, #7f1d1d, #991b1b);
    padding: 1.2rem;
    border-radius: 16px;
    color: #fee2e2;
    font-weight: 600;
    margin-top: 1.2rem;
}}

.footer {{
    text-align: center;
    margin-top: 3rem;
    color: #cbd5e1;
    font-size: 0.85rem;
}}
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# Load Model (SAFE FOR RENDER)
# -------------------------------------------------
download_model()
model = tf.keras.models.load_model(MODEL_PATH)
IMG_SIZE = 224

# -------------------------------------------------
# UI
# -------------------------------------------------
st.markdown("""
<div class="nav">
  <div class="logo">🍊 CITRUS AI</div>
  <div class="menu">
    <a href="https://sandra-portfolio-u6z8.onrender.com/contact.html"
       class="cta-contact"
       target="_blank"
       rel="noopener noreferrer">
       Contact
    </a>
  </div>
</div>
""", unsafe_allow_html=True)

st.markdown("<div class='hero-title'>HLB Disease Detection</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='hero-sub'>AI-powered detection of Huanglongbing disease in citrus leaves using deep learning.</div>",
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Upload Citrus Leaf Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, width=340)

    img = image.resize((IMG_SIZE, IMG_SIZE))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)[0][0]

    if prediction > 0.5:
        st.markdown(
            f"<div class='danger'>❌ HLB Infected<br>Confidence: {prediction*100:.2f}%</div>",
            unsafe_allow_html=True
        )
        st.progress(int(prediction * 100))
    else:
        st.markdown(
            f"<div class='success'>✅ Healthy Leaf<br>Confidence: {(1-prediction)*100:.2f}%</div>",
            unsafe_allow_html=True
        )
        st.progress(int((1 - prediction) * 100))

st.markdown(
    "<div class='footer'>© 2025 Citrus AI • Intelligent Agriculture using Deep Learning</div>",
    unsafe_allow_html=True
)
