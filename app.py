
import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import json

# 1. Page Configuration (App එක ලස්සන කරන්න)
st.set_page_config(
    page_title="Smart Waste Classifier",
    page_icon="♻️",
    layout="centered"
)

# App Title & UI Header
st.title("♻️ Smart Waste Classification System")
st.write("Upload an image of waste material, and the AI will classify its category.")
st.markdown("---")

# 2. Load Model and Class Names
@st.cache_resource # App එක speed කරන්න model එක cache කරලා තියාගන්නවා
def load_assets():
    model = tf.keras.models.load_model('model.keras')
    with open('class_names.json', 'r') as f:
        class_names = json.load(f)
    return model, class_names

try:
    model, class_names = load_assets()
except Exception as e:
    st.error("Error loading model or class names. Make sure 'model.keras' and 'class_names.json' are in the same folder.")
    st.stop()

# 3. Image Upload Section
uploaded_file = st.file_uploader("Choose a waste image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not str and uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption="📷 Uploaded Image", use_container_width=True)
    
    st.write("🔄 *Classifying...*")
    
    # 4. Image Preprocessing (Model එක train කරපු විදියටම preprocess කරන්න ඕනේ)
    # Image size එක 224x224 ට resize කරනවා
    img_resized = image.resize((224, 224))
    # RGB image එකක් බවට convert කරනවා (PNG වගේ ආවොත් channels 4ක් තියෙන්න පුළුවන් නිසා)
    img_rgb = img_resized.convert("RGB")
    # Array එකක් බවට හරවනවා
    img_array = np.array(img_rgb)
    # Rescale කරනවා (0-1 range)
    img_scaled = img_array / 255.0
    # Batch dimension එකක් එකතු කරනවා (1, 224, 224, 3)
    img_batch = np.expand_dims(img_scaled, axis=0)
    
    # 5. Prediction
    predictions = model.predict(img_batch)[0]
    
    # වැඩිම probability එක තියෙන class index එක ගන්නවා
    predicted_class_idx = np.argmax(predictions)
    predicted_class = class_names[predicted_class_idx].capitalize()
    confidence = predictions[predicted_class_idx] * 100
    
    # 6. Display Results
    st.markdown("### 🎯 Prediction Result")
    
    # Result card එකක් display කිරීම
    st.success(f"**Category:** {predicted_class}")
    st.info(f"**Confidence Level:** {confidence:.2f}%")
    
    # 7. Probabilities for All Classes (Requirement එකක්)
    st.markdown("---")
    st.markdown("#### 📊 Probability Distribution for All Categories")
    
    for idx, name in enumerate(class_names):
        prob = predictions[idx] * 100
        # Progress bar එකක් සහ text එකක් විදියට හැම class එකකම probability එක පෙන්වනවා
        st.write(f"**{name.capitalize()}**: {prob:.2f}%")
        st.progress(int(prob))
