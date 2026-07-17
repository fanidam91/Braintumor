"""
Global configuration file for the Brain Tumor Detection project.
Centralizes environment paths, catalog names, schema structures, MLflow registry settings,
and modeling hyperparameters for execution both in Databricks and locally.
"""

import os

# Unity Catalog and Schema settings
CATALOG_NAME = "adb_core_data_dev_aue"
SCHEMA_NAME = "default"

# Full path templates for Delta Tables
METADATA_TABLE = f"{CATALOG_NAME}.{SCHEMA_NAME}.tumor_metadata"
PREDICTIONS_TABLE = f"{CATALOG_NAME}.{SCHEMA_NAME}.tumor_predictions"

# MLflow Configurations
MLFLOW_EXPERIMENT_PATH = "/Shared/brain_tumor_detection"
REGISTERED_MODEL_NAME = f"{CATALOG_NAME}.{SCHEMA_NAME}.brain_tumor_model"

# Data Path Configuration
# In Databricks, images are stored in a Volume or DBFS. Locally they are placed in a 'data' subfolder.
IS_DATABRICKS = "DATABRICKS_RUNTIME_VERSION" in os.environ

if IS_DATABRICKS:
    # Use Databricks Unity Catalog Volume path if it exists, else fall back to DBFS tmp path
    BASE_DIR = f"/Volumes/{CATALOG_NAME}/{SCHEMA_NAME}/brain_tumor_volume"
    # Fallback DBFS path if Volumes are not configured
    DBFS_FALLBACK_DIR = "dbfs:/tmp/brain_tumor/data"
else:
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
    DBFS_FALLBACK_DIR = BASE_DIR

RAW_DATA_DIR = os.path.join(BASE_DIR, "raw")
PREPROCESSED_DATA_DIR = os.path.join(BASE_DIR, "preprocessed")

# Image Preprocessing Hyperparameters
IMAGE_SIZE = (224, 224)
INPUT_SHAPE = (224, 224, 3)
BATCH_SIZE = 32
NUM_CLASSES = 4
CLASS_NAMES = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]

# Training Hyperparameters
EPOCHS = 15
LEARNING_RATE = 1e-4
FINE_TUNE_EPOCHS = 10
FINE_TUNE_LEARNING_RATE = 1e-5

# Split Ratios
TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

# Hyperparameter search space boundaries (for Hyperopt)
MAX_TUNING_EVALS = 8
