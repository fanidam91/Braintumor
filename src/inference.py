"""
Inference Module.
Implements distributed batch prediction using Spark Pandas UDFs with cached model loaders
and writes results to Delta Lake.
"""

import os
import pandas as pd
import numpy as np
import tensorflow as tf
from src.config import (
    CLASS_NAMES, 
    IMAGE_SIZE, 
    PREDICTIONS_TABLE,
    IS_DATABRICKS
)

class ModelLoader:
    """
    Singleton-style class to cache the loaded model in Spark executors
    to avoid re-loading on every batch of a partition.
    """
    _model = None
    _loaded_uri = None

    @classmethod
    def get_model(cls, model_uri):
        if cls._model is None or cls._loaded_uri != model_uri:
            import mlflow
            print(f"Loading MLflow model from: {model_uri}")
            cls._model = mlflow.tensorflow.load_model(model_uri)
            cls._loaded_uri = model_uri
        return cls._model

def preprocess_local_image(path):
    """
    Loads and preprocesses a single image for standard numpy inference.
    """
    try:
        img_bytes = tf.io.read_file(path)
        img = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
        img = tf.image.convert_image_dtype(img, tf.float32)
        img = tf.image.resize(img, IMAGE_SIZE)
        return img.numpy()
    except Exception as e:
        print(f"Error preprocessing image at {path}: {e}")
        # Return empty/zero array if loading fails
        return np.zeros((*IMAGE_SIZE, 3), dtype=np.float32)

def predict_batch_numpy(model, paths):
    """
    Performs numpy batch prediction on a list of image paths.
    """
    images = [preprocess_local_image(p) for p in paths]
    images_batch = np.stack(images, axis=0)
    
    # Predict
    preds = model.predict(images_batch)
    
    results = []
    for pred in preds:
        pred_idx = np.argmax(pred)
        predicted_label = CLASS_NAMES[pred_idx]
        confidence = float(pred[pred_idx])
        
        results.append({
            "predicted_label": predicted_label,
            "confidence": confidence,
            "glioma_prob": float(pred[0]),
            "meningioma_prob": float(pred[1]),
            "no_tumor_prob": float(pred[2]),
            "pituitary_prob": float(pred[3])
        })
        
    return results

def get_pandas_udf_inference_fn(model_uri):
    """
    Generates a Pandas UDF function pointing to the specified model URI.
    """
    from pyspark.sql.functions import pandas_udf
    from pyspark.sql.types import StructType, StructField, StringType, DoubleType
    
    udf_schema = StructType([
        StructField("predicted_label", StringType(), True),
        StructField("confidence", DoubleType(), True),
        StructField("glioma_prob", DoubleType(), True),
        StructField("meningioma_prob", DoubleType(), True),
        StructField("no_tumor_prob", DoubleType(), True),
        StructField("pituitary_prob", DoubleType(), True)
    ])
    
    @pandas_udf(udf_schema)
    def predict_images_udf(paths_series: pd.Series) -> pd.DataFrame:
        # Load model using executor-level cache
        model = ModelLoader.get_model(model_uri)
        
        # Batch predict paths
        results = predict_batch_numpy(model, paths_series.tolist())
        
        # Convert to Pandas DataFrame matching schema
        return pd.DataFrame(results)
        
    return predict_images_udf

def run_batch_inference(input_df, model_uri, output_table=PREDICTIONS_TABLE):
    """
    Runs batch predictions on the input_df (Spark or Pandas DataFrame)
    and saves results to Delta Table (or local Parquet fallback).
    """
    from src.data_ingestion import get_spark_session
    spark = get_spark_session()
    
    if spark is not None and not isinstance(input_df, pd.DataFrame):
        print(f"Running Spark distributed batch prediction using model: {model_uri}")
        # Build Pandas UDF
        predict_udf = get_pandas_udf_inference_fn(model_uri)
        
        # Apply UDF
        predictions_df = input_df.withColumn("prediction_struct", predict_udf("image_path"))
        
        # Flatten predictions structure
        final_df = predictions_df.select(
            "image_path",
            "label",
            "prediction_struct.predicted_label",
            "prediction_struct.confidence",
            "prediction_struct.glioma_prob",
            "prediction_struct.meningioma_prob",
            "prediction_struct.no_tumor_prob",
            "prediction_struct.pituitary_prob"
        )
        
        # Add a timestamp column
        from pyspark.sql.functions import current_timestamp
        final_df = final_df.withColumn("prediction_timestamp", current_timestamp())
        
        # Ensure database exists
        db_name = output_table.rsplit(".", 1)[0]
        spark.sql(f"CREATE SCHEMA IF NOT EXISTS {db_name}")
        
        # Write results to Delta Lake
        print(f"Saving predictions to Delta Table: {output_table}")
        final_df.write.format("delta").mode("append").option("mergeSchema", "true").saveAsTable(output_table)
        print("Predictions Delta table appended successfully.")
        return final_df
    else:
        # Local Pandas fallback
        print("Spark not available. Running local batch prediction...")
        import mlflow
        model = mlflow.tensorflow.load_model(model_uri)
        
        df = input_df.copy() if isinstance(input_df, pd.DataFrame) else input_df.toPandas()
        
        preds_list = predict_batch_numpy(model, df['image_path'].tolist())
        preds_df = pd.DataFrame(preds_list)
        
        # Combine
        final_df = pd.concat([df.reset_index(drop=True), preds_df.reset_index(drop=True)], axis=1)
        final_df['prediction_timestamp'] = pd.Timestamp.now()
        
        fallback_path = os.path.join(os.path.dirname(output_table), "predictions_fallback.parquet")
        # Ensure dir exists
        os.makedirs(os.path.dirname(fallback_path), exist_ok=True)
        
        print(f"Saving local prediction results to Parquet: {fallback_path}")
        final_df.to_parquet(fallback_path)
        return final_df
if __name__ == "__main__":
    pass
