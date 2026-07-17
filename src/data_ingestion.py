"""
Data Ingestion Module.
Scans the MRI image directories, parses labels, partitions data into train/val/test splits,
and logs the file metadata to a central Delta Lake table.
"""

import os
import random
from PIL import Image
import pandas as pd
from src.config import (
    RAW_DATA_DIR, 
    METADATA_TABLE, 
    TRAIN_SPLIT, 
    VAL_SPLIT, 
    TEST_SPLIT,
    CLASS_NAMES,
    IS_DATABRICKS
)

def get_spark_session():
    """
    Returns an active SparkSession if available, or attempts to build one.
    """
    try:
        from pyspark.sql import SparkSession
        # In Databricks, SparkSession is already pre-configured as 'spark'
        return SparkSession.builder.getOrCreate()
    except ImportError:
        return None

def scan_raw_images(raw_dir=RAW_DATA_DIR):
    """
    Scans the raw data folder and returns a list of dictionaries with image metadata.
    """
    metadata_list = []
    
    if not os.path.exists(raw_dir):
        raise FileNotFoundError(f"Raw data directory not found at: {raw_dir}. Please run generate_mock_data.py first.")

    for class_name in CLASS_NAMES:
        class_path = os.path.join(raw_dir, class_name)
        if not os.path.isdir(class_path):
            continue
            
        for file_name in os.listdir(class_path):
            if not file_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
                
            file_path = os.path.join(class_path, file_name)
            file_size = os.path.getsize(file_path)
            
            # Determine split deterministically or pseudo-randomly
            # Using random seed to ensure consistent splitting
            rand_val = random.random()
            if rand_val < TRAIN_SPLIT:
                split = "train"
            elif rand_val < (TRAIN_SPLIT + VAL_SPLIT):
                split = "val"
            else:
                split = "test"
                
            # Read image dimensions
            try:
                with Image.open(file_path) as img:
                    width, height = img.size
                    img_format = img.format
            except Exception as e:
                print(f"Skipping corrupted image {file_path}: {e}")
                continue
                
            metadata_list.append({
                "image_path": file_path.replace("\\", "/"),
                "label": class_name,
                "file_size_bytes": int(file_size),
                "width": int(width),
                "height": int(height),
                "format": img_format,
                "split": split
            })
            
    return metadata_list

def ingest_metadata_to_delta(raw_dir=RAW_DATA_DIR, table_name=METADATA_TABLE):
    """
    Scans raw images and registers the metadata into Delta Lake (or parquet local fallback).
    """
    metadata = scan_raw_images(raw_dir)
    df = pd.DataFrame(metadata)
    
    spark = get_spark_session()
    
    if spark is not None:
        print(f"Ingesting {len(df)} metadata rows to Delta Table: {table_name}")
        # Create Spark DataFrame from Pandas
        spark_df = spark.createDataFrame(df)
        
        # Ensure schema database exists
        db_name = table_name.rsplit(".", 1)[0]
        spark.sql(f"CREATE SCHEMA IF NOT EXISTS {db_name}")
        
        # Write to Delta
        spark_df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(table_name)
        print("Delta Table successfully written!")
        return spark_df
    else:
        # Local fallback without Spark
        fallback_path = os.path.join(os.path.dirname(raw_dir), "tumor_metadata_fallback.parquet")
        print(f"Spark not found. Saving metadata locally as Parquet: {fallback_path}")
        df.to_parquet(fallback_path)
        return df

if __name__ == "__main__":
    # Ingest metadata
    ingest_metadata_to_delta()
