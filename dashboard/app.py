"""
Streamlit Dashboard for Brain Tumor Detection.
Enables real-time MRI image uploading, displays classification confidence,
renders interactive Grad-CAM heatmap overlays, and shows historical Delta Lake prediction logs.
"""

import os
import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import tensorflow as tf
from PIL import Image
import mlflow

from src.config import (
    CLASS_NAMES, 
    IMAGE_SIZE, 
    REGISTERED_MODEL_NAME, 
    PREDICTIONS_TABLE,
    IS_DATABRICKS
)
from src.explainability import get_gradcam_heatmap, generate_gradcam_overlay, find_last_conv_layer
from src.inference import predict_batch_numpy

# Page Configuration
st.set_page_config(
    page_title="NeuroScan AI | Brain Tumor Detection Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Design & Aesthetics
st.markdown("""
<style>
    /* Main container styling */
    .main {
        background-color: #0f1116;
        color: #e2e8f0;
        font-family: 'Outfit', sans-serif;
    }
    
    /* Card design */
    .metric-card {
        background: rgba(22, 28, 36, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 20px;
        box-shadow: 0 4px 20px 0 rgba(0, 0, 0, 0.3);
    }
    
    /* Glow text */
    .glow-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #ffffff;
        text-shadow: 0 0 15px rgba(59, 130, 246, 0.5);
        margin-bottom: 1rem;
    }
    
    /* Status styling */
    .status-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
    }
    .badge-tumor { background-color: #ef4444; color: #ffffff; }
    .badge-clean { background-color: #10b981; color: #ffffff; }
</style>
""", unsafe_allow_html=True)

# Helper to load model with cache
@st.cache_resource
def load_ml_model():
    """
    Loads the registered model from MLflow Registry or falls back to local H5 weights.
    """
    # 1. Try MLflow Registry
    try:
        model_uri = f"models:/{REGISTERED_MODEL_NAME}/latest"
        model = mlflow.tensorflow.load_model(model_uri)
        return model, f"MLflow Registry ({model_uri})"
    except Exception as e:
        pass
        
    # 2. Try Local checkpoint directory search
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # Look in the workspace for any .h5 files
    for root, _, files in os.walk(project_dir):
        for f in files:
            if f.endswith(".h5") and "tuning" not in f:
                path = os.path.join(root, f)
                try:
                    model = tf.keras.models.load_model(path)
                    return model, f"Local Checkpoint ({os.path.basename(path)})"
                except Exception:
                    continue
                    
    # 3. Create dummy model for UI representation if nothing is found
    # (So dashboard remains fully testable even without training)
    print("Warning: Creating uninitialized CNN for dashboard visualization.")
    from src.models import build_custom_cnn
    model = build_custom_cnn()
    model.compile(optimizer='adam', loss='categorical_crossentropy')
    return model, "Uninitialized Model (Fallback Baseline)"

# Load historical predictions
def load_prediction_history():
    """
    Loads historical prediction logs from Delta Lake or local parquet backup.
    """
    if IS_DATABRICKS:
        try:
            from src.data_ingestion import get_spark_session
            spark = get_spark_session()
            df = spark.table(PREDICTIONS_TABLE).toPandas()
            return df
        except Exception:
            pass
            
    # Fallback to local Parquet
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fallback_path = os.path.join(project_dir, "data", "predictions_fallback.parquet")
    if os.path.exists(fallback_path):
        return pd.read_parquet(fallback_path)
        
    # Empty DataFrame if no logs exist
    return pd.DataFrame(columns=[
        "image_path", "label", "predicted_label", "confidence", 
        "glioma_prob", "meningioma_prob", "no_tumor_prob", "pituitary_prob", "prediction_timestamp"
    ])

# Initialize Model
model, model_source = load_ml_model()

# Header Section
st.markdown("<h1 class='glow-header'>🧠 NeuroScan AI</h1>", unsafe_allow_html=True)
st.subheader("Production-Grade MRI Brain Tumor Detection & Localisation System")
st.write(f"**Connected Model Engine:** `{model_source}`")

# Sidebar configurations
st.sidebar.image("https://img.icons8.com/color/144/brain.png", width=100)
st.sidebar.markdown("### Dashboard Control")
uploaded_file = st.sidebar.file_uploader("Upload MRI Brain Scan (PNG/JPG)", type=["png", "jpg", "jpeg"])

# Layout splitting
col_predict, col_analytics = st.columns([3, 2])

with col_predict:
    st.markdown("### 🔍 MRI Analysis & Localisation")
    
    if uploaded_file is not None:
        # Create temp folder to save uploaded image
        temp_dir = os.path.join(os.getcwd(), "temp")
        os.makedirs(temp_dir, exist_ok=True)
        temp_path = os.path.join(temp_dir, uploaded_file.name)
        
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
            
        # Display analysis progress
        with st.spinner("Processing scan and running neural network inference..."):
            # Load and preprocess
            img_bytes = tf.io.read_file(temp_path)
            img_tensor = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
            img_tensor = tf.image.convert_image_dtype(img_tensor, tf.float32)
            img_tensor = tf.image.resize(img_tensor, IMAGE_SIZE)
            img_input = tf.expand_dims(img_tensor, axis=0)
            
            # Predict
            preds = model.predict(img_input)[0]
            pred_idx = np.argmax(preds)
            predicted_class = CLASS_NAMES[pred_idx]
            confidence = preds[pred_idx]
            
            # Grad-CAM heatmap
            last_conv = find_last_conv_layer(model)
            heatmap = get_gradcam_heatmap(img_input, model, last_conv_layer_name=last_conv, pred_index=pred_idx)
            overlay_img = generate_gradcam_overlay(temp_path, heatmap, alpha=0.45)
            
        # UI Presentation of results
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.write("**Prediction Outcome:**")
            badge_class = "badge-clean" if predicted_class == "no_tumor" else "badge-tumor"
            st.markdown(f"<span class='status-badge {badge_class}'>{predicted_class.replace('_', ' ')}</span>", unsafe_allow_html=True)
        with c2:
            st.write("**Confidence Level:**")
            st.metric(label="Confidence", value=f"{confidence:.2%}")
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Images Side-by-Side
        st.write("**Visualisations:**")
        img_col1, img_col2 = st.columns(2)
        with img_col1:
            st.image(uploaded_file, caption="Original MRI Scan", use_column_width=True)
        with img_col2:
            st.image(overlay_img, caption=f"Grad-CAM Visual Hotspot ({predicted_class})", use_column_width=True)
            
        # Plotly probabilities bar chart
        prob_df = pd.DataFrame({
            "Tumor Class": [c.replace('_', ' ').title() for c in CLASS_NAMES],
            "Probability": [float(p) for p in preds]
        })
        fig_probs = px.bar(
            prob_df, x="Probability", y="Tumor Class", orientation="h",
            title="Class Probability Distribution",
            color="Probability",
            color_continuous_scale="Viridis",
            range_x=[0, 1]
        )
        fig_probs.update_layout(
            template="plotly_dark",
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            height=280
        )
        st.plotly_chart(fig_probs, use_container_width=True)
        
        # Clean up temp file
        try:
            os.remove(temp_path)
        except Exception:
            pass
            
    else:
        # Default empty state
        st.info("👈 Please upload an MRI scan in the sidebar panel to perform diagnosis.")
        # Load default logo/mock visual if available
        # st.image(...)

with col_analytics:
    st.markdown("### 📊 Prediction Analytics")
    history_df = load_prediction_history()
    
    if not history_df.empty:
        # Class distribution of predictions
        dist_counts = history_df['predicted_label'].value_counts().reset_index()
        dist_counts.columns = ['Predicted Class', 'Count']
        
        fig_dist = px.pie(
            dist_counts, values='Count', names='Predicted Class',
            title="Historical Prediction Distribution",
            hole=0.4,
            color_discrete_sequence=px.colors.qualitative.Pastel
        )
        fig_dist.update_layout(
            template="plotly_dark",
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            height=300
        )
        st.plotly_chart(fig_dist, use_container_width=True)
        
        # Confidence trend chart
        history_df['prediction_timestamp'] = pd.to_datetime(history_df['prediction_timestamp'])
        history_df_sorted = history_df.sort_values(by='prediction_timestamp')
        
        fig_trend = px.line(
            history_df_sorted, x='prediction_timestamp', y='confidence',
            title="Diagnosis Confidence Over Time",
            markers=True
        )
        fig_trend.update_layout(
            template="plotly_dark",
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            height=300
        )
        st.plotly_chart(fig_trend, use_container_width=True)
        
    else:
        st.info("No historical analytics available yet. Complete a batch prediction or upload images to gather logs.")

# Bottom log viewer table
st.markdown("---")
st.markdown("### 📜 Diagnostic Ingestion & Inference History Logs (Delta Lake)")
if not history_df.empty:
    st.dataframe(
        history_df[[
            "prediction_timestamp", "predicted_label", "confidence", 
            "glioma_prob", "meningioma_prob", "no_tumor_prob", "pituitary_prob"
        ]].sort_values(by="prediction_timestamp", ascending=False),
        use_container_width=True
    )
else:
    st.write("Prediction Delta table is currently empty.")
