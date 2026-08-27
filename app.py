# app.py
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
import cv2
from datetime import datetime
import os

st.set_page_config(page_title="Auditable Brain Tumor XAI Framework", layout="wide")

LOG_FILE = "forensic_medical_audit_trail.csv"
MODEL_PATH = "medical_brain_tumor_model.h5"

def append_to_log(filename, prediction, confidence, status, notes):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = {
        "Timestamp": [timestamp],
        "Image_File": [filename],
        "Clinical_Prediction": [prediction],
        "Confidence_Score": [f"{confidence:.2f}%"],
        "Physician_Action": [status],
        "Justification_Notes": [notes]
    }
    df = pd.DataFrame(log_entry)
    if not os.path.isfile(LOG_FILE):
        df.to_csv(LOG_FILE, index=False)
    else:
        df.to_csv(LOG_FILE, mode='a', header=False, index=False)

@st.cache_resource
def load_trained_medical_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f" Missing Model File! Run training script first.")
        st.stop()
    return tf.keras.models.load_model(MODEL_PATH)

model = load_trained_medical_model()

# CRITICAL FIX: Explicitly match the Keras directory sorting framework
CLINICAL_CLASSES = {0: "Healthy Brain (No Tumor Detected)", 1: "Brain Tumor Detected"}

def generate_real_gradcam(img_array, model):
    # Dig into sequential layers to access the base network
    base_extractor = model.layers[1] 
    target_layer = base_extractor.get_layer("out_relu")
    
    grad_model = tf.keras.models.Model(
        inputs=[base_extractor.input],
        outputs=[target_layer.output]
    )
    
    # Process the internal rescaling layer before computing gradients
    rescaled_input = model.layers[0](img_array)
    
    with tf.GradientTape() as tape:
        conv_outputs = grad_model(rescaled_input)
        x = model.layers[2](conv_outputs) # Global Pooling
        x = model.layers[3](x)            # Dense 128
        x = model.layers[4](x)            # Dropout
        predictions = model.layers[5](x)  # Softmax output
        
        top_class_idx = tf.argmax(predictions[0])
        top_activation = predictions[:, top_class_idx]

    grads = tape.gradient(top_activation, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-10)
    return heatmap.numpy()

# Streamlit UI Configuration
st.title("Live Clinical XAI Decision Support Interface")
st.markdown("---")

uploaded_file = st.file_uploader("Upload Patient Brain MRI Slice", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Read file directly into an RGB image matrix
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    opencv_img = cv2.imdecode(file_bytes, 1)
    img_rgb = cv2.cvtColor(opencv_img, cv2.COLOR_BGR2RGB)
    
    # Resize to match network tensor input schema
    img_resized = cv2.resize(img_rgb, (224, 224))
    img_array = np.expand_dims(img_resized, axis=0)
    img_array = img_array.astype(np.float32) # Handover raw floats; internal Rescaling layer handles the rest!
    
    # Execute Prediction
    predictions = model.predict(img_array)
    pred_idx = np.argmax(predictions[0])
    label_output = CLINICAL_CLASSES[pred_idx]
    confidence_output = predictions[0][pred_idx] * 100
    
    # Generate Grad-CAM Map
    heatmap_raw = generate_real_gradcam(img_array, model)
    heatmap_resized = cv2.resize(heatmap_raw, (img_rgb.shape[1], img_rgb.shape[0]))
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    
    diagnostic_overlay = cv2.addWeighted(img_rgb, 0.65, heatmap_color, 0.35, 0)
    
    # Display Layout
    col1, col2 = st.columns(2)
    with col1:
        st.image(img_rgb, caption="Input Patient Brain MRI", use_container_width=True)
    with col2:
        st.image(diagnostic_overlay, caption="Grad-CAM Clinical Localization Map", use_container_width=True)
        
    st.metric(label="AI Model Classification Result", value=label_output, delta=f"{confidence_output:.2f}% System Certainty")
    
    # Debug telemetry displayed safely in sidebar to track down any lingering edge cases
    st.sidebar.markdown("### 🛠️ Live Debug Telemetry")
    st.sidebar.write(f"Raw Output Array probabilities: `{predictions[0]}`")
    st.sidebar.write(f"Chosen Index: `{pred_idx}`")

    # Forensic Accountability Interface
    st.markdown("---")
    st.subheader(" Post-Inference Forensic Validation Gateway")
    
    action = st.radio("Do you legally endorse the neural network's visual localization?", ("Verify & Authorize", "Override & Dispute"))
    notes = st.text_area("Provide comprehensive clinical remarks (Mandatory for log submission):")
    
    if st.button("Authorize Entry & Append Log"):
        if not notes.strip():
            st.error("Action Blocked: Accountability rules require structured clinical text to sign off on diagnostic data.")
        else:
            append_to_log(uploaded_file.name, label_output, confidence_output, action, notes)
            st.success(" Diagnostic session successfully locked into secure CSV audit ledger.")
            st.dataframe(pd.read_csv(LOG_FILE).tail(5), use_container_width=True)