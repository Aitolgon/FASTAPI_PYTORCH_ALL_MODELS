import streamlit as st
import requests
from PIL import Image


def check_number():

    API_URL = "http://127.0.0.1:8001/predict/"

    st.set_page_config(
        page_title="MNIST Predict",
        page_icon="🔢",
        layout="centered"
    )

    st.title("MNIST Predict")

    st.subheader("Загрузить изображение с цифрой")

    uploaded_file = st.file_uploader(
        "Выберите изображение",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_file:

        image = Image.open(uploaded_file)

        st.image(
            image,
            caption="Загруженное изображение",
            width=200
        )

        if st.button("Определить цифру"):

            with st.spinner("Модель думает..."):

                files = {
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        uploaded_file.type
                    )
                }

                response = requests.post(API_URL, files=files)

                if response.status_code == 200:

                    result = response.json()

                    st.success(
                        f"Модель думает, что это цифра : {result['Trouser']}"
                    )

                else:
                    st.error("Ошибка соединения с API")