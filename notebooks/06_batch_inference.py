# Databricks notebook source
# MAGIC %md
# MAGIC # Distributed Batch Prediction using PySpark and Delta Lake
# MAGIC 
# MAGIC This notebook runs distributed batch inference on MRI images stored in DBFS/Volumes using our registered TensorFlow model from the Model Registry.
# MAGIC 
# MAGIC It loads the model, applies a Spark Pandas UDF, and writes the predictions, confidence scores, class probability distributions, and execution timestamps back to a permanent Delta Table.
# MAGIC 
# MAGIC **Source Metadata:** `adb_core_data_dev_aue.default.tumor_metadata`  
# MAGIC **Target Table:** `adb_core_data_dev_aue.default.tumor_predictions`

# COMMAND ----------

# MAGIC %pip install -r ../requirements.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

from src.config import REGISTERED_MODEL_NAME, METADATA_TABLE, PREDICTIONS_TABLE
from src.data_ingestion import get_spark_session
from src.inference import run_batch_inference

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Load Image Metadata Spark DataFrame
# MAGIC We select the test set images as our target batch for inference.

# COMMAND ----------

spark = get_spark_session()

# Read the metadata table
metadata_spark_df = spark.table(METADATA_TABLE)

# Filter for images in the test set to simulate unlabeled batch inference
batch_input_df = metadata_spark_df.filter("split = 'test'")

print(f"Total images scheduled for batch prediction: {batch_input_df.count()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Load Registered Model and Execute Spark Batch Inference

# COMMAND ----------

model_uri = f"models:/{REGISTERED_MODEL_NAME}/latest"
print(f"Executing batch prediction using model from registry: {model_uri}")

# Perform distributed prediction using Pandas UDF wrapper
predictions_spark_df = run_batch_inference(
    input_df=batch_input_df,
    model_uri=model_uri,
    output_table=PREDICTIONS_TABLE
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Inspect Prediction Delta Lake Table
# MAGIC Let's query the prediction outputs to verify the tables are successfully updated.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT predicted_label, count(1) as total_predictions, avg(confidence) as mean_confidence
# MAGIC FROM adb_core_data_dev_aue.default.tumor_predictions
# MAGIC GROUP BY predicted_label
# MAGIC ORDER BY total_predictions DESC

# COMMAND ----------

# Display sample of predictions table
display(predictions_spark_df.limit(10))
