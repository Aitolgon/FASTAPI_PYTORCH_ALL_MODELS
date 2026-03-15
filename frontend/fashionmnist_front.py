import streamlit as st
import requests
from PIL import Image


def check_fashionmnist():

    st.title("FashionMNIST Prediction")

    file = st.file_uploader("Upload image", type=["png","jpg","jpeg"])

    if file is not None:

        image = Image.open(file)
        st.image(image, caption="Uploaded Image")

        if st.button("Определите цифру"):

            response = requests.post(
                "http://127.0.0.1:8001/predict/",
                files={"file": file.getvalue()}
            )

            result = response.json()

            st.success(f"Prediction: {result['prediction']}")