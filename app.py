# app.py  (démo Streamlit, sans OpenCV)
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.extract_features import extract_features_from_image, IMG_SIZE

st.set_page_config(page_title="Style de tenue", page_icon="👗")
st.title("Quel est le style de cette tenue ?")


@st.cache_resource
def load_model():
    return joblib.load("models/style_classifier.joblib")


bundle = load_model()
up = st.file_uploader("Choisissez une photo", type=["jpg", "jpeg", "png", "webp"])

if up:
    pil = Image.open(up).convert("RGB")
    st.image(pil, width=320)

    arr = np.asarray(pil.resize((IMG_SIZE, IMG_SIZE)))
    m = IMG_SIZE // 8
    arr = arr[m:-m, m:-m]

    feats = extract_features_from_image(arr)
    X = pd.DataFrame([feats])[bundle["columns"]]
    proba = bundle["model"].predict_proba(X)[0]
    classes = bundle["encoder"].classes_

    st.subheader("Style prédit : " + classes[proba.argmax()])
    st.bar_chart(pd.Series(proba, index=classes))