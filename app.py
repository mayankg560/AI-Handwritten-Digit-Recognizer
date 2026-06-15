import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from streamlit_drawable_canvas import st_canvas
import matplotlib.pyplot as plt

# Load model
model = tf.keras.models.load_model("models/digit_model.h5")

st.set_page_config(page_title="Digit Recognizer", page_icon="✍️")

st.title("AI Handwritten Digit Recognizer")

st.write("Draw a digit below:")

# Drawing canvas
canvas_result = st_canvas(
    fill_color="black",
    stroke_width=20,
    stroke_color="white",
    background_color="black",
    width=280,
    height=280,
    drawing_mode="freedraw",
    key="canvas",
)

# Prediction
if canvas_result.image_data is not None:

    img = canvas_result.image_data

    # Convert image
    img = Image.fromarray((img[:, :, 0]).astype('uint8'))

    img = img.resize((28, 28))

    img_array = np.array(img)

   

    img_array = img_array / 255.0

    img_array = img_array.reshape(1, 28, 28, 1)

    prediction = model.predict(img_array)

    predicted_digit = np.argmax(prediction)

    confidence = np.max(prediction) * 100

    st.subheader("Prediction")

    st.success("Predicted Digit: " + str(predicted_digit))

    st.write("Confidence: " + str(round(confidence, 2)) + "%")

    # Probability Chart
    st.subheader("Prediction Probabilities")

    fig, ax = plt.subplots()

    ax.bar(range(10), prediction[0])

    ax.set_xlabel("Digits")

    ax.set_ylabel("Probability")

    st.pyplot(fig)