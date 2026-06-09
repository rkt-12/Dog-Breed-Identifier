import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# 1. Page Configuration
st.set_page_config(page_title="Dog Breed Classifier", page_icon="🐶")

# 2. Load Model & Classes (Cached)
@st.cache_resource
def load_model():
    # Paths match your root folder structure
    model = tf.keras.models.load_model("final_dog_breed_model.keras")
    classes = np.load("class_names.npy", allow_pickle=True)
    return model, classes

st.title("Dog Breed Identification")
st.markdown("Upload an image of a dog to identify its breed!")

# Load model with a spinner
with st.spinner("Loading model... (this may take a moment)"):
    model, class_names = load_model()

IMG_SIZE = 384  # Must match the training input size

# 3. Preprocessing Function
def process_image(image):
    # Resize to the model's expected input size
    img = image.resize((IMG_SIZE, IMG_SIZE))
    img_array = tf.keras.utils.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)  # Create batch axis
    return img_array

# 4. File Uploader
uploaded_file = st.file_uploader("Choose a dog image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_container_width=True)
    
    # Predict button
    if st.button('Identify Breed'):
        with st.spinner('Analyzing...'):
            # Preprocess and Predict
            processed_img = process_image(image)
            predictions = model.predict(processed_img)
            
            # Get Top Prediction
            score = tf.nn.softmax(predictions[0])
            top_class = class_names[np.argmax(score)]
            confidence = 100 * np.max(score)

            # Display Result
            st.success(f"**Prediction:** {top_class}")
            st.info(f"**Confidence:** {confidence:.2f}%")

            st.write("### Top 3 Probabilities:")

            top_3_indices = np.argsort(score)[-3:][::-1]

            for i in top_3_indices:
                breed = class_names[i]
                prob = score[i] * 100
                st.write(f"- **{breed}**: {prob:.2f}%")
