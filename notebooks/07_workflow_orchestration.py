# Databricks notebook source
# MAGIC %md
# MAGIC # End-to-End Brain Tumor ML Pipeline Orchestration
# MAGIC 
# MAGIC This notebook acts as the master coordinator. It executes the entire machine learning lifecycle inside Databricks by running child notebooks sequentially:
# MAGIC 
# MAGIC 1. **Ingestion & Data Generation**: `01_data_ingestion`
# MAGIC 2. **Exploratory Data Analysis**: `02_eda`
# MAGIC 3. **Model Training & Comparison**: `03_model_training`
# MAGIC 4. **Hyperparameter Tuning & Registry**: `04_hyperparameter_tuning`
# MAGIC 5. **Explainability & Grad-CAM**: `05_explainability`
# MAGIC 6. **Distributed Batch Predictions**: `06_batch_inference`
# MAGIC 
# MAGIC It can be triggered as a single scheduled task in Databricks Workflows.

# COMMAND ----------

import json

def run_notebook(notebook_name, timeout_seconds=1800, arguments={}):
    """
    Executes a child notebook and handles logging and exceptions.
    """
    print("=" * 80)
    print(f"Orchestrator: Initiating child notebook '{notebook_name}'...")
    print("=" * 80)
    
    try:
        # Run notebook using Databricks utilities
        result = dbutils.notebook.run(
            path=notebook_name, 
            timeout_seconds=timeout_seconds, 
            arguments=arguments
        )
        print(f"Orchestrator: Notebook '{notebook_name}' completed successfully.")
        print(f"Result Output: {result}\n")
        return result
    except Exception as e:
        print(f"CRITICAL ERROR: Notebook '{notebook_name}' failed with exception: {e}")
        raise RuntimeError(f"Pipeline Execution halted due to failure in '{notebook_name}'") from e

# COMMAND ----------

# MAGIC %md
# MAGIC ## Execute ML Lifecycle Pipeline

# COMMAND ----------

# 1. Ingestion
run_notebook("01_data_ingestion", timeout_seconds=1200)

# 2. EDA
run_notebook("02_eda", timeout_seconds=900)

# 3. Model Training (CNN, ResNet50, MobileNetV2, EfficientNetB0)
run_notebook("03_model_training", timeout_seconds=3600)

# 4. Hyperparameter Tuning and Best Model Registration
run_notebook("04_hyperparameter_tuning", timeout_seconds=3600)

# 5. Explainability (Grad-CAM overlays)
run_notebook("05_explainability", timeout_seconds=1200)

# 6. Distributed Batch Inference
run_notebook("06_batch_inference", timeout_seconds=1200)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Pipeline Completion Summary

# COMMAND ----------

summary = {
    "status": "SUCCESS",
    "message": "All steps of the Brain Tumor ML lifecycle completed successfully.",
    "catalog": "adb_core_data_dev_aue",
    "schema": "default",
    "metadata_table": "adb_core_data_dev_aue.default.tumor_metadata",
    "predictions_table": "adb_core_data_dev_aue.default.tumor_predictions"
}

dbutils.notebook.exit(json.dumps(summary, indent=2))
