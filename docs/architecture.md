# Architectural Design - NeuroScan AI

This document details the production-grade architectural layers designed for the NeuroScan AI Brain Tumor Detection and Localisation system on Databricks.

---

## System Architecture Layers

```mermaid
graph TD
    subgraph Data Layer
        A1[Raw MRI scans in Volumes/DBFS] --> A2[(Delta Lake Table: tumor_metadata)]
    end
    
    subgraph Processing Layer
        A2 --> B1[tf.data.Dataset Pipeline]
        B1 --> B2[Resizing & Normalisation]
        B2 --> B3[Augmentation Layer]
        B3 --> B4[Autotuning & Prefetching]
    end
    
    subgraph Modeling & Tracking Layer
        B4 --> C1[CNN / ResNet50 / MobileNetV2 / EfficientNetB0]
        C1 --> C2[MLflow Run Tracking]
        C1 --> C3[Hyperopt Optimization]
        C3 --> C4[Unity Catalog Model Registry]
    end
    
    subgraph Serving Layer
        C4 --> D1[Spark Distributed Pandas UDF]
        D1 --> D2[(Delta Lake Table: tumor_predictions)]
        C4 --> D3[Streamlit App Serving]
        D2 --> D3
    end
```

---

## 1. Storage & Ingestion Layer
- **Databricks Volumes**: Used for high-throughput image file storage. Volumes provide POSIX-like file access directly within the Databricks workspace.
- **Delta Lake (Delta Tables)**: File pointers, labels, size attributes, and dataset splits are recorded in `tumor_metadata`. Storing this metadata in Delta format provides transaction reliability (ACID), schema enforcement, and versioning.

## 2. Preprocessing & Input Pipelines
- **TensorFlow `tf.data` Pipelines**: Rather than reading all images into RAM, `tf.data` streams files from disk asynchronously.
- **Data Augmentation**: Integrated inside the model compilation phase via Keras Preprocessing Layers (`RandomFlip`, `RandomRotation`, `RandomZoom`). Running augmentations as part of the model allows computations to run on the GPU.
- **Performance Optimization**: 
  - `.cache()` stores preprocessed files in local cluster SSD cache after the first epoch.
  - `.shuffle(buffer_size)` ensures uniform batch distributions.
  - `.prefetch(tf.data.AUTOTUNE)` runs data loading in the background on the CPU while the GPU processes the current batch.

## 3. Deep Learning Engine
We implement four architectures to showcase diverse capabilities:
1. **Custom CNN Baseline**: Provides a clean parameter-lean benchmark.
2. **ResNet50**: A deep residual network demonstrating strong representational capacity.
3. **MobileNetV2**: A resource-constrained network optimized for low latency and edge deployment.
4. **EfficientNetB0**: A state-of-the-art network scaled across width, depth, and resolution for optimal parameter efficiency.

## 4. Tracking & Registry Layer
- **MLflow Tracking**: Tracks parameters (learning rate, dropout, optimizer), metrics history per epoch, evaluation plots, and registered artifacts.
- **Unity Catalog Model Registry**: Houses versioned model assets with clear transition phases (`Staging`, `Production`, `Archived`).

## 5. Inference & Visualization Layer
- **Distributed Inference**: Uses a **Spark Pandas UDF** for scalable batch inference on large Delta tables. Pre-loading the TensorFlow model in the executor worker processes using a singleton caching wrapper minimizes startup overhead.
- **Grad-CAM explainability**: Utilizes backpropagation gradients of the target class score with respect to the final convolutional layer activations. The resulting weight grid is resized, colored using a `JET` colormap, and blended with the raw grayscale MRI scan.
- **Interactive UI**: Streamlit leverages cached MLflow models and Plotly to enable drag-and-drop diagnostic scans and display prediction history from Delta Lake.
