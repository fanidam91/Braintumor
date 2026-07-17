# Databricks notebook source
# MAGIC %md
# MAGIC # Brain Tumor Hyperparameter Tuning with Hyperopt & Spark
# MAGIC 
# MAGIC This notebook performs hyperparameter tuning using **Hyperopt**. In Databricks, we use `SparkTrials` to parallelize execution of trials across the cluster.
# MAGIC 
# MAGIC We tune:
# MAGIC 1. Learning Rate
# MAGIC 2. Optimizer (Adam vs SGD)
# MAGIC 3. Dropout Rate
# MAGIC 4. Batch Size
# MAGIC 
# MAGIC The model with the highest validation accuracy is registered to Unity Catalog as `adb_core_data_dev_aue.default.brain_tumor_model`.

# COMMAND ----------

# MAGIC %pip install -r ../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os
import tempfile
import numpy as np
import pandas as pd
import tensorflow as tf
import mlflow
import mlflow.tensorflow
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK
from src.config import (
    METADATA_TABLE, 
    MLFLOW_EXPERIMENT_PATH, 
    REGISTERED_MODEL_NAME,
    INPUT_SHAPE,
    NUM_CLASSES,
    IS_DATABRICKS,
    MAX_TUNING_EVALS
)
from src.data_ingestion import get_spark_session
from src.preprocessing import prepare_splits
from src.models import build_custom_cnn, compile_model
from src.training import get_training_callbacks

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Initialize Databricks/MLflow Setup

# COMMAND ----------

spark = get_spark_session()
mlflow.set_experiment(MLFLOW_EXPERIMENT_PATH)

# Retrieve metadata
metadata_df = spark.table(METADATA_TABLE).toPandas()

# Define Hyperopt search space
space = {
    'learning_rate': hp.loguniform('learning_rate', np.log(1e-5), np.log(1e-3)),
    'dropout': hp.uniform('dropout', 0.2, 0.5),
    'optimizer': hp.choice('optimizer', ['adam', 'sgd']),
    'batch_size': hp.choice('batch_size', [16, 32])
}

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Define Objective Function
# MAGIC Hyperopt minimizes the objective. Therefore, we will return `1.0 - val_accuracy` as the loss.

# COMMAND ----------

def objective(params):
    # Retrieve hyperparameters
    lr = params['learning_rate']
    dropout = params['dropout']
    optimizer_name = params['optimizer']
    batch_size = params['batch_size']
    
    # We must construct fresh tf.data pipelines for each batch_size candidate
    train_ds, val_ds, _ = prepare_splits(metadata_df, batch_size=batch_size)
    
    # Build Custom CNN baseline
    model = build_custom_cnn(
        input_shape=INPUT_SHAPE,
        num_classes=NUM_CLASSES,
        dropout_rate=dropout
    )
    model = compile_model(model, learning_rate=lr, optimizer_name=optimizer_name)
    
    # Train for a few epochs during tuning to keep it fast
    epochs = 4
    
    # Setup temporary save path
    with tempfile.TemporaryDirectory() as tmp_dir:
        model_save_path = os.path.join(tmp_dir, "tuning_model.h5")
        callbacks = [
            tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)
        ]
        
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs,
            callbacks=callbacks,
            verbose=0 # Suppress outputs during search
        )
        
        # Evaluate validation performance
        val_loss, val_acc = model.evaluate(val_ds, verbose=0)
        
    # Return metrics for Hyperopt
    return {
        'loss': 1.0 - val_acc, 
        'status': STATUS_OK,
        # Log custom metrics to show up in Hyperopt trial tables
        'val_accuracy': val_acc,
        'val_loss': val_loss
    }

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Run Tuning Search
# MAGIC In Databricks, we leverage SparkTrials for parallel evaluations. Locally we use standard Trials.

# COMMAND ----------

# Start parent mlflow run to group nested tuning trials
with mlflow.start_run(run_name="Hyperopt_Tuning_Parent") as parent_run:
    
    if IS_DATABRICKS:
        from hyperopt import SparkTrials
        # Parallel trials across Spark nodes
        trials = SparkTrials(parallelism=2)
        print("Executing parallel Hyperopt tuning via SparkTrials...")
    else:
        trials = Trials()
        print("Executing sequential Hyperopt tuning via Trials...")
        
    best_params_indices = fmin(
        fn=objective,
        space=space,
        algo=tpe.suggest,
        max_evals=MAX_TUNING_EVALS,
        trials=trials
    )
    
    # Map index choices back to value strings
    optimizers = ['adam', 'sgd']
    batch_sizes = [16, 32]
    
    best_lr = float(best_params_indices['learning_rate'])
    best_dropout = float(best_params_indices['dropout'])
    best_opt = optimizers[int(best_params_indices['optimizer'])]
    best_bs = batch_sizes[int(best_params_indices['batch_size'])]
    
    print("\n" + "="*50)
    print("HYPERPARAMETER TUNING COMPLETED")
    print("="*50)
    print(f"Optimal Learning Rate: {best_lr:.6f}")
    print(f"Optimal Dropout Rate:  {best_dropout:.4f}")
    print(f"Optimal Optimizer:     {best_opt}")
    print(f"Optimal Batch Size:    {best_bs}")
    
    # Log parent parameters
    mlflow.log_param("best_learning_rate", best_lr)
    mlflow.log_param("best_dropout", best_dropout)
    mlflow.log_param("best_optimizer", best_opt)
    mlflow.log_param("best_batch_size", best_bs)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Retrain Best Model & Register to Unity Catalog Model Registry

# COMMAND ----------

print("Retraining the model fully using the optimized hyperparameters...")

train_ds, val_ds, test_ds = prepare_splits(metadata_df, batch_size=best_bs)

best_model = build_custom_cnn(
    input_shape=INPUT_SHAPE,
    num_classes=NUM_CLASSES,
    dropout_rate=best_dropout
)
best_model = compile_model(best_model, learning_rate=best_lr, optimizer_name=best_opt)

with mlflow.start_run(run_name="Best_Optimized_CNN") as run:
    with tempfile.TemporaryDirectory() as tmp_dir:
        model_save_path = os.path.join(tmp_dir, "optimized_cnn.h5")
        callbacks = get_training_callbacks(model_save_path)
        
        # Log parameters
        mlflow.log_params({
            "learning_rate": best_lr,
            "dropout": best_dropout,
            "optimizer": best_opt,
            "batch_size": best_bs,
            "epochs": 10
        })
        
        best_model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=10,
            callbacks=callbacks,
            verbose=1
        )
        
        # Load best weights
        if os.path.exists(model_save_path):
            best_model.load_weights(model_save_path)
            
        # Log final model and Register
        print(f"Registering model in MLflow Model Registry at: {REGISTERED_MODEL_NAME}")
        
        # Log to registry
        mlflow.tensorflow.log_model(
            tf_saved_model_dir=tmp_dir,
            artifact_path="model",
            keras_model=best_model,
            registered_model_name=REGISTERED_MODEL_NAME
        )
        
print("Tuned model successfully trained and registered!")
