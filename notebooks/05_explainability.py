# Databricks notebook source
# MAGIC %md
# MAGIC # Model Explainability with Grad-CAM (Gradient-weighted Class Activation Mapping)
# MAGIC 
# MAGIC This notebook validates model predictions. It generates Grad-CAM overlays to show exactly which region of the brain MRI (e.g. tumor boundary) influenced the classification decision.
# MAGIC 
# MAGIC **Model Registry:** `adb_core_data_dev_aue.default.brain_tumor_model`

# COMMAND ----------

# MAGIC %pip install -r ../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os
import tempfile
import numpy as np
import tensorflow as tf
import mlflow
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.graph_objects as go
from PIL import Image

from src.config import REGISTERED_MODEL_NAME, METADATA_TABLE, CLASS_NAMES
from src.data_ingestion import get_spark_session
from src.explainability import get_gradcam_heatmap, generate_gradcam_overlay, find_last_conv_layer

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Load Registered Model from MLflow
# MAGIC We load the latest version of our registered model.

# COMMAND ----------

model_uri = f"models:/{REGISTERED_MODEL_NAME}/latest"
print(f"Loading registered model from URI: {model_uri}")
try:
    model = mlflow.tensorflow.load_model(model_uri)
    print("Registered model loaded successfully.")
except Exception as e:
    print(f"Could not load model from registry ({e}). Attempting to locate locally...")
    # Local fallback
    model_dir = os.path.abspath(os.path.join(os.getcwd(), "..", "models"))
    # We will search for any local .h5 checkpoint
    h5_files = [os.path.join(r, f) for r, d, fs in os.walk(model_dir) for f in fs if f.endswith('.h5')]
    if h5_files:
        model = tf.keras.models.load_model(h5_files[0])
        print(f"Loaded fallback local model: {h5_files[0]}")
    else:
        raise FileNotFoundError("No registered model or local H5 weights found.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Load Sample Images from Delta Table

# COMMAND ----------

spark = get_spark_session()
df_meta = spark.table(METADATA_TABLE).toPandas()

# Grab one sample path representing each tumor class
samples = {}
for name in CLASS_NAMES:
    class_df = df_meta[df_meta['label'] == name]
    if not class_df.empty:
        samples[name] = class_df.sample(1, random_state=42).iloc[0]['image_path']

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Run Grad-CAM Generation & Visualization

# COMMAND ----------

# Detect last convolutional layer name
last_conv_name = find_last_conv_layer(model)
print(f"Target convolutional layer for Grad-CAM: {last_conv_name}")

# COMMAND ----------

for tumor_class, img_path in samples.items():
    print("=" * 60)
    print(f"Generating Grad-CAM for Class: {tumor_class}")
    print(f"Source Image: {img_path}")
    
    # 1. Load and prepare image for tensorflow model input
    img_bytes = tf.io.read_file(img_path)
    img_tensor = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
    img_tensor = tf.image.convert_image_dtype(img_tensor, tf.float32)
    img_tensor = tf.image.resize(img_tensor, (224, 224))
    
    # Add batch dimension: (1, 224, 224, 3)
    img_input = tf.expand_dims(img_tensor, axis=0)
    
    # 2. Get predictions
    preds = model.predict(img_input)
    pred_idx = np.argmax(preds[0])
    pred_label = CLASS_NAMES[pred_idx]
    confidence = preds[0][pred_idx]
    
    print(f"Model Prediction: {pred_label} (Confidence: {confidence:.2%})")
    
    # 3. Compute Grad-CAM heatmap
    heatmap = get_gradcam_heatmap(img_input, model, last_conv_layer_name=last_conv_name, pred_index=pred_idx)
    
    # 4. Generate the overlay image
    overlay = generate_gradcam_overlay(img_path, heatmap, alpha=0.4)
    
    # 5. Display side-by-side using Plotly subplots
    original_img = Image.open(img_path).convert("RGB")
    
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Original MRI Scan", f"Grad-CAM Heatmap ({pred_label})"))
    
    # Add original scan
    fig.add_trace(go.Image(z=np.array(original_img)), row=1, col=1)
    
    # Add overlay scan
    fig.add_trace(go.Image(z=np.array(overlay)), row=1, col=2)
    
    fig.update_layout(
        title_text=f"Explainability Analysis - {tumor_class} (Predicted: {pred_label} - {confidence:.1%})",
        template="plotly_dark",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        height=500
    )
    fig.show()
    
    # 6. Log Grad-CAM figure as an artifact to MLflow if an active run exists
    if mlflow.active_run():
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_name = f"gradcam_{tumor_class}.png"
            overlay.save(os.path.join(tmp_dir, file_name))
            mlflow.log_artifact(os.path.join(tmp_dir, file_name), "gradcam_visualizations")
