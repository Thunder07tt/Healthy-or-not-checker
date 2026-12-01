import streamlit as st
import numpy as np
from PIL import Image, ImageOps
from keras.models import load_model

st.set_page_config(page_title="Everyday Food or Occasional Treat?", page_icon="🥗")

@st.cache_resource
def load_everything():
    model = load_model("keras_model.h5", compile=False)
    with open("labels.txt") as f:
        # lines look like "0 Fruit & vegetables"
        labels = [line.strip().split(" ", 1)[1] for line in f]
    return model, labels

model, labels = load_everything()

st.title("🥗 Everyday Food or Occasional Treat?")
st.write("Upload a photo of food or take one, and the AI will guess which group it belongs to.")
st.info("For learning only, not medical or nutrition advice. No single food is 'good' or 'bad'; a balanced diet is what matters.")

choice = st.radio("Choose input:", ["Upload a photo", "Use camera"], horizontal=True)
file = st.file_uploader("Upload a food photo", type=["jpg", "jpeg", "png"]) if choice == "Upload a photo" else st.camera_input("Take a photo")

if file is not None:
    image = Image.open(file).convert("RGB")
    st.image(image, caption="Your photo", use_container_width=True)

    # Teachable Machine models expect 224x224 images scaled to [-1, 1]
    image = ImageOps.fit(image, (224, 224), Image.Resampling.LANCZOS)
    data = (np.asarray(image).astype(np.float32) / 127.5) - 1
    data = np.expand_dims(data, axis=0)

    probs = model.predict(data)[0]
    best = int(np.argmax(probs))

    st.subheader(f"Prediction: {labels[best]}")
    st.write(f"Confidence: {probs[best]*100:.1f}%")
    if probs[best] < 0.6:
        st.warning("The AI isn't very sure about this one. Try a clearer photo.")

    st.write("All scores:")
    for label, p in zip(labels, probs):
        st.progress(float(p), text=f"{label}: {p*100:.1f}%")
