# Databricks notebook source
# MAGIC %md
# MAGIC # Brain Tumor Ingestion & Mock Data Setup
# MAGIC 
# MAGIC This notebook initiates the ML pipeline by setting up synthetic MRI scan images (if Volume/DBFS is not already populated) and ingesting file metadata into a central Delta Table.
# MAGIC 
# MAGIC **Catalog:** `adb_core_data_dev_aue`  
# MAGIC **Schema:** `default`  
# MAGIC **Table:** `adb_core_data_dev_aue.default.tumor_metadata`

# COMMAND ----------

# MAGIC %pip install -r ../requirements.txt

# COMMAND ----------

# Restart python interpreter to load installed libraries
dbutils.library.restartPython()

# COMMAND ----------

import os
from src.config import RAW_DATA_DIR, METADATA_TABLE, CATALOG_NAME, SCHEMA_NAME
from src.generate_mock_data import setup_mock_dataset
from src.data_ingestion import ingest_metadata_to_delta

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Initialize raw MRI directory in Databricks Volumes
# MAGIC If no files exist in the designated Volume, programmatically generate synthetic scans.

# COMMAND ----------

# Create parent directories for Volume if executing for the first time
if not os.path.exists(RAW_DATA_DIR):
    print(f"Creating raw directories: {RAW_DATA_DIR}")
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    
# Generate mock dataset for execution validation
if len(os.listdir(RAW_DATA_DIR)) == 0:
    print("Designated MRI directory is empty. Generating synthetic data...")
    setup_mock_dataset(num_samples_per_class=100, output_dir=RAW_DATA_DIR)
else:
    print("Raw MRI files already present. Skipping generation.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Extract metadata and create Delta Table
# MAGIC Scans files, extracts size details, sets data partition splits (Train/Val/Test), and saves to Delta Lake.

# COMMAND ----------

spark_df = ingest_metadata_to_delta(raw_dir=RAW_DATA_DIR, table_name=METADATA_TABLE)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Inspect Delta Lake Metadata
# MAGIC Let's query the newly created Delta table `tumor_metadata` to verify schema and data counts.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT split, label, count(1) as total_scans, avg(file_size_bytes)/1024 as avg_kb
# MAGIC FROM adb_core_data_dev_aue.default.tumor_metadata
# MAGIC GROUP BY split, label
# MAGIC ORDER BY split, label

# COMMAND ----------

# Display sample metadata rows
display(spark_df.limit(10))
