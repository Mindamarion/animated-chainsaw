import streamlit as st
import cv2
import numpy as np
from keras_facenet import FaceNet
import pickle

# load FaceNet
embedder = FaceNet()

# load trained classifier
model = pickle.load(open("svm_classifier.pkl", "rb"))

st.title("Face Recognition App")

uploaded_file = st.file_uploader("Upload an image", type=["jpg","png","jpeg"])
if uploaded_file is not None:
    # read image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    st.image(img, channels="BGR")

    # detect face (assuming face already cropped in preprocessing)
    img_resized = cv2.resize(img, (160, 160))
    face_pixels = img_resized.astype('float32')

    # standardize
    mean, std = face_pixels.mean(), face_pixels.std()
    face_pixels = (face_pixels - mean) / std
    samples = np.expand_dims(face_pixels, axis=0)

    # get embedding
    embedding = embedder.embeddings(samples)

    # predict
    prediction = model.predict(embedding)
    prob = model.predict_proba(embedding)

    st.write(f"Prediction: {prediction[0]} (confidence {np.max(prob)*100:.2f}%)")
