# NeuroScan AI: End-to-End Brain Tumor Detection on Databricks

NeuroScan AI is a production-grade, end-to-end Machine Learning lifecycle system built to ingest, preprocess, train, tune, register, explain, and serve deep learning models for classification and localization of brain tumors from MRI scans.

This system is designed specifically to run inside **Databricks** (Workspace or Community Edition) and leverages **PySpark**, **Delta Lake**, **TensorFlow**, **MLflow**, and **Streamlit**.

---

## 🚀 Key Project Features

1. **Delta Lake Storage**: Uses a managed Delta Table (`tumor_metadata`) for schema-enforced, transactional metadata.
2. **Optimized TensorFlow Input Pipelines**: Leverages `tf.data.Dataset` mapping, local SSD caching, data augmentation, shuffling, and autotuned prefetching.
3. **Multi-Model Benchmark Evaluation**: Automatically trains and tracks four distinct convolutional architectures:
   - Custom Conv2D Baseline
   - ResNet50
   - MobileNetV2
   - EfficientNetB0
4. **Hyperparameter Tuning via Hyperopt**: Parallelizes trial execution using Spark executor threads (`SparkTrials`) with nested MLflow tracking.
5. **Grad-CAM explainability**: Highlights tumor regions (explainability hotspots) by backpropagating predicted target class gradients to the final convolutional feature maps.
6. **Distributed Spark Pandas UDF Inference**: Scalable batch inference on large Delta Tables utilizing a cached model loader.
7. **Interactive Dashboard**: A custom Streamlit application utilizing Plotly to render diagnostic predictions, Grad-CAM overlays, and historical Delta logs.
8. **Automated Orchestration**: Scheduled multi-task Databricks Workflow specifications.

---

## 📂 Repository Folder Structure

```
Braintumor/
├── README.md                           # Main documentation & setup guide
├── requirements.txt                     # Project dependencies
├── notebooks/                           # Databricks Notebooks (Python format)
│   ├── 01_data_ingestion.py             # Data ingestion & metadata creation
│   ├── 02_eda.py                        # Exploratory Data Analysis & visualisations
│   ├── 03_model_training.py             # Model training (4 architectures) & MLflow
│   ├── 04_hyperparameter_tuning.py      # Hyperparameter tuning using Hyperopt
│   ├── 05_explainability.py             # Grad-CAM heatmap visualization
│   ├── 06_batch_inference.py            # Spark distributed batch predictions
│   └── 07_workflow_orchestration.py     # End-to-end job orchestration
├── src/                                 # Reusable core library packages
│   ├── config.py                        # Path & hyperparameter configurations
│   ├── data_ingestion.py                # Ingestion helper functions
│   ├── eda_helpers.py                   # Plotting & image analysis functions
│   ├── preprocessing.py                 # tf.data pipelines & augmentation
│   ├── models.py                        # CNN, ResNet50, MobileNetV2, EfficientNetB0 architectures
│   ├── training.py                      # Callbacks, custom training routines, MLflow logging
│   ├── explainability.py                # Grad-CAM mathematical implementation
│   ├── inference.py                     # Batch prediction & Spark UDF wrappers
│   └── generate_mock_data.py            # Synthetic MRI dataset generator for self-contained testing
├── workflows/                           # Databricks Workflows configurations
│   └── brain_tumor_workflow.json        # JSON definition for Databricks Job
├── dashboard/                           # Streamlit Web Application
│   └── app.py                           # Interactive Streamlit dashboard
├── docs/                                # Detailed technical documents
│   ├── architecture.md                  # Comprehensive architectural overview
│   ├── workflow.md                      # Workflow design explanation
│   └── interview_questions.md           # Interview questions & preparation answers
└── tests/                               # Local test suite
    └── test_pipelines.py                # Unit tests for preprocessing & training
```

---

## 🛠️ Installation & Setup

### A. Execution inside Databricks
1. Clone this repository into your Databricks workspace using **Repos**:
   - Go to `Repos` -> `Add Repo`.
   - Enter your Git Repository URL.
2. Ensure you are running a Databricks Runtime for Machine Learning (e.g., **14.3 LTS ML** or higher). This pre-installs TensorFlow, PySpark, Hyperopt, and MLflow.
3. Open `notebooks/01_data_ingestion` and run it to initialize raw synthetic scan datasets and write the `tumor_metadata` table under your Catalog: `adb_core_data_dev_aue.default`.

### B. Local Development & Testing
To run tests and the Streamlit dashboard locally:
```bash
# 1. Clone the repository
git clone <repo-url>
cd Braintumor

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate mock MRI dataset locally
python -m src.generate_mock_data

# 4. Run automated tests
python -m unittest discover -s tests
```

---

## 💻 Execution Workflows

### 1. Training & Hyperparameter Tuning
- To train all 4 models sequentially and compare their test metrics (Accuracy, Precision, Recall, F1), run:  
  👉 [03_model_training.py](file:///c:/Users/fanid/Desktop/Projects/Braintumor/notebooks/03_model_training.py)
- To run parallel hyperparameter search on the cluster and register the optimal weights to Unity Catalog, run:  
  👉 [04_hyperparameter_tuning.py](file:///c:/Users/fanid/Desktop/Projects/Braintumor/notebooks/04_hyperparameter_tuning.py)

### 2. Grad-CAM explainability
- Visualise spatial activations for predictions made by the registered model:  
  👉 [05_explainability.py](file:///c:/Users/fanid/Desktop/Projects/Braintumor/notebooks/05_explainability.py)

### 3. Distributed Batch Inference
- Trigger parallel predictions on the test dataset and update the Delta Predictions table:  
  👉 [06_batch_inference.py](file:///c:/Users/fanid/Desktop/Projects/Braintumor/notebooks/06_batch_inference.py)

### 4. Running the Streamlit Dashboard
To launch the NeuroScan AI user interface, execute the following command:
```bash
streamlit run dashboard/app.py
```

---

## 📚 Technical Documentation Links
For deep architectural discussions and interview preparation:
- 🗺️ **Architecture Design**: Read [architecture.md](file:///c:/Users/fanid/Desktop/Projects/Braintumor/docs/architecture.md)
- 🔀 **Orchestration Workflow**: Read [workflow.md](file:///c:/Users/fanid/Desktop/Projects/Braintumor/docs/workflow.md)
- 👨‍💻 **Interview Preparation Q&A**: Read [interview_questions.md](file:///c:/Users/fanid/Desktop/Projects/Braintumor/docs/interview_questions.md)
