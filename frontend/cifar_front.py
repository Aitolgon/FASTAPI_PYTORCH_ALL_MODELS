import streamlit as st
import requests


def check_cifar():

    st.title("CIFAR10 Image Classifier")

    file = st.file_uploader("Upload image")

    if file is not None:

        st.image(file)

        if st.button("Predict"):

            response = requests.post(
                "http://127.0.0.1:8001/predict",
                files={"file": file.getvalue()}
            )

            result = response.json()

        st.success(f'Модель думает, что это: {result["Predict"]}')