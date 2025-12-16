import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="Brain Tumor Detection",
    page_icon="🧠",
    layout="centered"
)

# Custom CSS for better aesthetics
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #ff4b4b;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #333;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-box {
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        margin-top: 20px;
    }
</style>
""", unsafe_allow_html=True)

# Load the model with caching
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("fine_tuning.keras")

try:
    model = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# Define class names
class_names = ['No', 'Yes']

# App Layout
st.markdown("<h1 class='main-header'>🧠 Yes/No Brain Tumor Classifier</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-header'>Upload an MRI image for instant analysis</p>", unsafe_allow_html=True)

# Upload image
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Open image
    img = Image.open(uploaded_file).convert('RGB')
    
    # Display processing spinner
    with st.spinner('Processing image...'):
        # Preprocessing (Preserved from original code)
        img_resized = img.resize((180, 180))
        img_array = np.array(img_resized)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = tf.keras.applications.vgg16.preprocess_input(img_array)

        # Predict
        pred_prob = model.predict(img_array)[0][0]
        
        # Determine result
        if pred_prob > 0.5:
            result = "YES"
            color = "red"
            message = "Tumor Detected"
        elif pred_prob > 0:
            result = "NO"
            color = "green"
            message = "No Tumor Detected"
        else:
            result = "UNKNOWN"
            color = "gray"
            message = "Uncertain Prediction"

    # Display results
    col1, col2 = st.columns(2)
    
    with col1:
        st.image(img, caption='Uploaded Scan', use_column_width=True)
        
    with col2:
        st.markdown("<br>", unsafe_allow_html=True) # Spacer
        if result == "YES":
            st.error(f"### {message}")
        elif result == "NO":
            st.success(f"### {message}")
        else:
            st.warning(f"### {message}")
            
        st.write(f"**Prediction:** {result}")
        
        # Probability display
        if pred_prob > 0.5:
            st.metric("Confidence Score", f"{pred_prob:.2f}")
        else:
            # Using scientific notation for very small numbers as requested
            st.metric("Confidence Score", f"{pred_prob:.2e}")
