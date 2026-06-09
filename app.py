import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# --------------------------------------------------
# Page Configuration
st.set_page_config(
    page_title="Dog Breed Classifier",
    page_icon="🐶",
    layout="centered"
)

# Load Model & Class Names (cached)
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        "classifier/final_dog_breed_model.keras",
        compile=False
    )
    classes = np.load(
        "classifier/class_names.npy",
        allow_pickle=True
    )
    return model, classes


st.title("🐶 Dog Breed Identification")
st.markdown("Upload an image of a dog to identify its breed.")

# Load model
with st.spinner("Loading model... (this may take a moment)"):    model, class_names = load_model()

IMG_SIZE = 384  # must match training size

# Image Preprocessing
def process_image(image):
    image = image.resize((IMG_SIZE, IMG_SIZE))
    img_array = tf.keras.utils.img_to_array(image)
    img_array = tf.expand_dims(img_array, axis=0)
    return img_array


# File Upload
uploaded_file = st.file_uploader(
    "Choose a dog image...",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    if st.button("Identify Breed"):

        with st.spinner("Analyzing image..."):

            # preprocess
            processed_img = process_image(image)

            # predict (logits)
            predictions = model.predict(processed_img)

            # convert logits → probabilities
            probabilities = tf.nn.softmax(predictions[0]).numpy()

            # top-1
            top_index = np.argmax(probabilities)
            top_class = class_names[top_index]
            confidence = probabilities[top_index] * 100

            st.success(f"**Prediction:** {top_class}")
            st.info(f"**Confidence:** {confidence:.2f}%")

            # Top 3 predictions
            st.write("---")
            st.write("### Top 3 Probabilities")

            top_3_indices = np.argsort(probabilities)[-3:][::-1]

            for i in top_3_indices:
                breed = class_names[i]
                prob = probabilities[i] * 100
                st.write(f"- **{breed}**: {prob:.2f}%")
