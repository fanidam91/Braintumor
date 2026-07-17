# Databricks notebook source
# MAGIC %md
# MAGIC # Brain Tumor Exploratory Data Analysis (EDA)
# MAGIC 
# MAGIC This notebook explores the dataset properties. It displays class distribution, image resolutions, checks for missing/corrupted files, and visualizes sample brain scans.
# MAGIC 
# MAGIC **Delta Table:** `adb_core_data_dev_aue.default.tumor_metadata`

# COMMAND ----------

# MAGIC %pip install -r ../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os
from src.config import METADATA_TABLE, RAW_DATA_DIR
from src.data_ingestion import get_spark_session
from src.eda_helpers import (
    analyze_class_distribution,
    analyze_image_resolutions,
    scan_for_corrupted_images,
    get_sample_scans
)
import plotly.express as px
from PIL import Image

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Load Delta Lake Metadata

# COMMAND ----------

spark = get_spark_session()
metadata_df = spark.table(METADATA_TABLE).toPandas()
print(f"Loaded {len(metadata_df)} rows from Delta metadata.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Corrupted & Missing Image Scanning

# COMMAND ----------

corrupted = scan_for_corrupted_images(RAW_DATA_DIR)
if len(corrupted) == 0:
    print("Verification complete: No corrupted or empty images found.")
else:
    print(f"WARNING: Found {len(corrupted)} corrupted images:")
    for path, err in corrupted:
        print(f"- {path}: {err}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Visualise Class Distribution

# COMMAND ----------

fig_dist, counts = analyze_class_distribution(metadata_df)
fig_dist.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Resolution & Aspect Ratio Analysis

# COMMAND ----------

fig_res = analyze_image_resolutions(metadata_df)
fig_res.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Visualize Sample MRI Images

# COMMAND ----------

samples = get_sample_scans(metadata_df)

for class_name, img_path in samples.items():
    print(f"Representative MRI scan for Class: {class_name}")
    print(f"Path: {img_path}")
    
    # Load and display using PIL
    img = Image.open(img_path)
    
    # Render with Plotly for interactive web display
    fig = px.imshow(img, binary_string=True, title=f"MRI Sample - {class_name}")
    fig.update_layout(
        template="plotly_dark",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        width=400,
        height=400
    )
    fig.show()
