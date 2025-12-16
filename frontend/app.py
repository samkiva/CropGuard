import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import requests
import pandas as pd

API_URL = "http://127.0.0.1:8000"

import os

# Define relative paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model_artifacts", "cropguard_model.tflite")
LABELS_PATH = os.path.join(BASE_DIR, "model_artifacts", "labels.txt")

def load_model():
    # Load TFLite model and allocate tensors.
    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    return interpreter

def load_labels():
    with open(LABELS_PATH, "r") as f:
        return [line.strip() for line in f.readlines()]

def preprocess_image(image):
    # Resize to (224, 224)
    image = image.resize((224, 224))
    # Convert to NumPy array
    img_array = np.array(image, dtype=np.float32)
    # Normalize pixel values to [0, 1]
    img_array = img_array / 255.0
    # Add batch dimension: (1, 224, 224, 3)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def main():
    st.set_page_config(page_title="CropGuard Edge", page_icon="🌿")
    
    # Sidebar Disclaimer
    st.sidebar.warning("⚠️ Prototype Mode: Running on Synthetic Data Model")
    st.sidebar.info("This dashboard demonstrates the inference pipeline using a locally trained TFLite model.")

    st.title("CropGuard Edge: AI Diagnostics Dashboard")
    st.markdown("Upload a leaf image to detect potential diseases.")

    # Load resources
    try:
        interpreter = load_model()
        labels = load_labels()
        
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
    except Exception as e:
        st.error(f"Error loading model or labels: {e}")
        return

    # File Uploader
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        try:
            # Display Image
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption='Uploaded Image', use_container_width=True)
            
            with st.spinner('Analyzing...'):
                # 1. Preprocess
                input_data = preprocess_image(image)

                # 2. Set Input Tensor
                interpreter.set_tensor(input_details[0]['index'], input_data)

                # 3. Invoke Interpreter
                interpreter.invoke()

                # 4. Get Result
                output_data = interpreter.get_tensor(output_details[0]['index'])
                
                # Get top prediction
                prediction_index = np.argmax(output_data[0])
                confidence = float(output_data[0][prediction_index])
                predicted_label = labels[prediction_index]

            # Display Results
            st.success(f"**Diagnosis:** {predicted_label}")
            st.metric(label="Confidence", value=f"{confidence * 100:.2f}%")
            
            # --- Save to Cloud Logic ---
            try:
                payload = {
                    "filename": uploaded_file.name,
                    "prediction": predicted_label,
                    "confidence": confidence
                }
                response = requests.post(f"{API_URL}/scans/", json=payload)
                if response.status_code == 200:
                    st.toast("✅ Scan logged to CropGuard Cloud Database", icon="☁️")
                else:
                    st.warning(f"Failed to log scan: {response.text}")
            except Exception as e:
                st.warning("⚠️ Database Offline - Running in Local Mode")
            # ---------------------------

            # Show raw probabilities
            with st.expander("See raw probabilities"):
                for i, label in enumerate(labels):
                    st.write(f"{label}: {output_data[0][i] * 100:.2f}%")

        except Exception as e:
            st.error(f"Error processing image: {e}")

    # --- Live Dashboard Section ---
    st.divider()
    st.subheader("📡 Live Network Stats")
    
    try:
        # Fetch stats
        stats_response = requests.get(f"{API_URL}/stats/")
        if stats_response.status_code == 200:
            stats = stats_response.json()
            st.metric("Total Scans Processed", stats['total_scans'])
            
            # Fetch recent scans
            scans_response = requests.get(f"{API_URL}/scans/")
            if scans_response.status_code == 200:
                scans_data = scans_response.json()
                if scans_data:
                    df = pd.DataFrame(scans_data)
                    st.dataframe(df[['id', 'filename', 'prediction', 'confidence', 'timestamp', 'is_verified']], use_container_width=True)
                else:
                    st.info("No scans recorded yet.")
        else:
            st.warning("Could not fetch stats from backend.")
            
    except Exception as e:
        st.info("Backend is currently offline. Start `uvicorn` to see live stats.")
    # ------------------------------

if __name__ == "__main__":
    main()
