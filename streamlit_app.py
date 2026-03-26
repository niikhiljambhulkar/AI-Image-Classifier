import os
import streamlit as st
import torch
from model_def import SimpleCNN, device, classes, predict_image

st.title("AI Image Classifier - Upload & Predict")

model_path = os.path.join(os.getcwd(), "image_classifier.pth")

# Prevent corrupted model load
if not os.path.exists(model_path) or os.path.getsize(model_path) < 1000:
    st.error("Model file missing or corrupted. Please run train_and_save_model.py first.")
    st.stop()

model = SimpleCNN(num_classes=len(classes)).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

uploaded_file = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])
if uploaded_file:
    st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)
    predicted_class = predict_image(model, uploaded_file, classes)
    st.success(f"Predicted Class: {predicted_class}")