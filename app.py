import streamlit as st
import numpy as np
from PIL import Image, ImageOps
from keras.models import load_model

st.set_page_config(page_title="Everyday Food or Occasional Treat? TESTING PROJECT", page_icon="🥗")

# Rough, typical info for each group. Edit the keywords and text to match your class names.
FOOD_INFO = {
    "fruit": {
        "icon": "🥦",
        "calories": "about 20-90 kcal per 100 g",
        "contains": "Fibre, vitamins, minerals and water. Usually low in fat.",
        "tip": "Great to have often. Aim for a variety of colours.",
    },
    "fast": {
        "icon": "🍔",
        "calories": "about 250-300 kcal per 100 g (a full meal can be 600-1000 kcal)",
        "contains": "Often high in fat, salt and refined carbs. Usually low in fibre.",
        "tip": "Fine sometimes. Adding a salad or choosing a smaller portion helps balance it.",
    },
    "sweet": {
        "icon": "🍰",
        "calories": "about 350-450 kcal per 100 g",
        "contains": "Often high in sugar and fat. Gives quick energy but few nutrients.",
        "tip": "Enjoy as an occasional treat, in small portions.",
    },
}

def get_info(label):
    """Match the model's label to an info entry by keyword."""
    name = label.lower()
    for keyword, info in FOOD_INFO.items():
        if keyword in name:
            return info
    return None

@st.cache_resource
def load_everything():
    model = load_model("keras_model.h5", compile=False)
    with open("labels.txt") as f:
        labels = [line.strip().split(" ", 1)[1] for line in f]
    return model, labels

model, labels = load_everything()

st.title("🥗 Everyday Food or Occasional Treat? TESTING PROJECT")
st.write("Upload a photo of food or take one, and the AI will guess which group it belongs to.")
st.info("For learning only, not medical or nutrition advice. No single food is 'good' or 'bad'; a balanced diet is what matters.")

choice = st.radio("Choose input:", ["Upload a photo", "Use camera"], horizontal=True)
file = st.file_uploader("Upload a food photo", type=["jpg", "jpeg", "png"]) if choice == "Upload a photo" else st.camera_input("Take a photo")

if file is not None:
    image = Image.open(file).convert("RGB")
    st.image(image, caption="Your photo", use_container_width=True)

    image = ImageOps.fit(image, (224, 224), Image.Resampling.LANCZOS)
    data = (np.asarray(image).astype(np.float32) / 127.5) - 1
    data = np.expand_dims(data, axis=0)

    probs = model.predict(data)[0]
    best = int(np.argmax(probs))

    st.subheader(f"Prediction: {labels[best]}")
    st.write(f"Confidence: {probs[best]*100:.1f}%")

    if probs[best] < 0.6:
        st.warning("The AI isn't very sure about this one. Try a clearer photo.")
    else:
        info = get_info(labels[best])
        if info:
            st.markdown(f"### {info['icon']} About this food group")
            st.write(f"**Typical calories:** {info['calories']}")
            st.write(f"**What it usually contains:** {info['contains']}")
            st.write(f"**Tip:** {info['tip']}")
            st.caption("These are rough averages for the whole group, not for the exact food in your photo. Portions and recipes change the numbers a lot.")

    st.write("All scores:")
    for label, p in zip(labels, probs):
        st.progress(float(p), text=f"{label}: {p*100:.1f}%")
