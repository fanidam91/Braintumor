# Databricks notebook source
# MAGIC %md
# MAGIC # Brain Tumor Model Training & MLflow Tracking
# MAGIC 
# MAGIC This notebook trains and evaluates multiple convolutional neural network architectures for brain tumor classification:
# MAGIC 1. **Custom CNN** from scratch
# MAGIC 2. **ResNet50** Transfer Learning
# MAGIC 3. **MobileNetV2** Transfer Learning
# MAGIC 4. **EfficientNetB0** Transfer Learning
# MAGIC 
# MAGIC MLflow tracks all parameters, metric histories, weights, and evaluation visualizations.

# COMMAND ----------

# MAGIC %pip install -r ../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os
import tempfile
import tensorflow as tf
import mlflow
import mlflow.tensorflow
from src.config import (
    METADATA_TABLE, 
    MLFLOW_EXPERIMENT_PATH, 
    BATCH_SIZE, 
    EPOCHS, 
    LEARNING_RATE,
    INPUT_SHAPE,
    NUM_CLASSES
)
from src.data_ingestion import get_spark_session
from src.preprocessing import prepare_splits
from src.models import (
    build_custom_cnn, 
    build_resnet50, 
    build_mobilenet_v2, 
    build_efficientnet_b0, 
    compile_model
)
from src.training import get_training_callbacks, evaluate_and_log_to_mlflow

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Detect hardware & set MLflow Experiment

# COMMAND ----------

# Detect GPU
gpus = tf.config.list_physical_devices('GPU')
if len(gpus) > 0:
    print(f"GPUs detected: {gpus}. Enabling GPU accelerated training.")
    # Configure memory growth to avoid locking up GPU memory
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
else:
    print("No GPU detected. Running training on CPU.")

# Configure MLflow Experiment
mlflow.set_experiment(MLFLOW_EXPERIMENT_PATH)
mlflow.tensorflow.autolog(log_models=False) # Disable autolog model saving to save space, we log models manually

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Load Data Metadata & Prepare Pipelines

# COMMAND ----------

spark = get_spark_session()
metadata_df = spark.table(METADATA_TABLE)

# Prepare tf.data split datasets
train_ds, val_ds, test_ds = prepare_splits(metadata_df, batch_size=BATCH_SIZE)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Run Model Training Loop
# MAGIC We will train the 4 models, compare their performance on the test set, and track them under separate MLflow runs.

# COMMAND ----------

model_constructors = {
    "Custom_CNN": lambda: build_custom_cnn(input_shape=INPUT_SHAPE, num_classes=NUM_CLASSES),
    "ResNet50_Transfer": lambda: build_resnet50(input_shape=INPUT_SHAPE, num_classes=NUM_CLASSES),
    "MobileNetV2_Transfer": lambda: build_mobilenet_v2(input_shape=INPUT_SHAPE, num_classes=NUM_CLASSES),
    "EfficientNetB0_Transfer": lambda: build_efficientnet_b0(input_shape=INPUT_SHAPE, num_classes=NUM_CLASSES)
}

# COMMAND ----------

performance_summary = {}

for model_name, constructor in model_constructors.items():
    print("=" * 60)
    print(f"Starting Training for: {model_name}")
    print("=" * 60)
    
    with mlflow.start_run(run_name=model_name) as run:
        # Build and compile model
        model = constructor()
        model = compile_model(model, learning_rate=LEARNING_RATE, optimizer_name="adam")
        
        # Temp dir for saving checkpoints
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_save_path = os.path.join(tmp_dir, f"{model_name}_best.h5")
            callbacks = get_training_callbacks(model_save_path)
            
            # Log specific architectural parameters
            mlflow.log_param("architecture", model_name)
            mlflow.log_param("batch_size", BATCH_SIZE)
            mlflow.log_param("optimizer", "adam")
            mlflow.log_param("base_learning_rate", LEARNING_RATE)
            
            # Train
            history = model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=EPOCHS,
                callbacks=callbacks,
                verbose=1
            )
            
            # Load best weights before testing
            if os.path.exists(model_save_path):
                model.load_weights(model_save_path)
                print("Loaded optimal validation weights from checkpoint.")
            
            # Evaluate on test set
            eval_metrics = evaluate_and_log_to_mlflow(model, test_ds, run_name=model_name)
            performance_summary[model_name] = eval_metrics
            
            # Log the model binary to MLflow registry
            # We save it as "model" artifact using tensorflow flavor
            mlflow.tensorflow.log_model(
                tf_saved_model_dir=tmp_dir, # This logs the folder contents
                artifact_path="model",
                keras_model=model,
                registered_model_name=None # We will register the absolute best later
            )
            
    print(f"Finished Run for: {model_name}. Metrics logged to MLflow.\n")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Model Comparison Summary

# COMMAND ----------

import pandas as pd
summary_data = []
for name, metrics in performance_summary.items():
    summary_data.append({
        "Model": name,
        "Accuracy": metrics["accuracy"],
        "Precision": metrics["precision"],
        "Recall": metrics["recall"],
        "F1-Score": metrics["f1"]
    })
    
summary_df = pd.DataFrame(summary_data)
display(summary_df)
