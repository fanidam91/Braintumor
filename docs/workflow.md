# Workflow Orchestration - NeuroScan AI

This document outlines the scheduled orchestration pipeline for the NeuroScan AI Brain Tumor Detection project.

---

## Workflow Graph

The lifecycle is automated using a multi-task Databricks Job. Below is the dependency tree of the tasks:

```mermaid
graph TD
    T1[data_ingestion] -->|Saves Metadata Table| T2[model_training]
    T2 -->|Logs Baseline Models| T3[hyperparameter_tuning]
    T3 -->|Registers Optimal Model| T4[explainability]
    T4 -->|Generates Grad-CAM Artifacts| T5[batch_inference]
    T5 -->|Appends Predictions Delta Table| T6[End Pipeline]
```

---

## Task Details

### 1. `data_ingestion`
- **Notebook**: `notebooks/01_data_ingestion`
- **Input**: Raw images inside Databricks Volumes.
- **Output**: Delta Table `adb_core_data_dev_aue.default.tumor_metadata`.
- **Details**: Performs validation scanning, splits image indices into Train/Val/Test directories, and writes metadata columns.

### 2. `model_training`
- **Notebook**: `notebooks/03_model_training`
- **Input**: Reads split metadata from Delta.
- **Output**: Logs four runs to MLflow containing training progress charts and evaluations.
- **Details**: Instantiates and trains CNN baseline, ResNet50, MobileNetV2, and EfficientNetB0 models sequentially, recording metrics like accuracy, loss, and validation progress.

### 3. `hyperparameter_tuning`
- **Notebook**: `notebooks/04_hyperparameter_tuning`
- **Input**: Uses training metadata table.
- **Output**: Registers the absolute best tuned CNN model to the Unity Catalog Model Registry at `adb_core_data_dev_aue.default.brain_tumor_model`.
- **Details**: Parallelizes tuning evaluations using **Hyperopt TPE** and Spark executor threads. Tunes dropout rate, batch sizes, learning rates, and optimizers.

### 4. `explainability`
- **Notebook**: `notebooks/05_explainability`
- **Input**: Loads the registered model and metadata table.
- **Output**: Generates Grad-CAM heatmap overlays and logs them as artifacts in MLflow.
- **Details**: Calculates backpropagation gradients on the target convolutional layer to highlight the pixels explaining the model decision.

### 5. `batch_inference`
- **Notebook**: `notebooks/06_batch_inference`
- **Input**: Target test image paths.
- **Output**: Appends inference predictions to the Delta Table `adb_core_data_dev_aue.default.tumor_predictions`.
- **Details**: Executes distributed inference on Spark utilizing a cached model loader inside a Pandas UDF.

---

## Scheduling and Automation
The workflow configuration is defined in `workflows/brain_tumor_workflow.json` and supports:
- **Quartz Cron Schedule**: Pre-configured to execute daily at 2:00 AM UTC (`0 0 2 * * ?`).
- **Cluster Strategy**: Configured with a dedicated Job Cluster running `14.3.x-cpu-ml-scala2.12` to guarantee clean library dependencies and minimize run costs by automatically terminating when execution finishes.
