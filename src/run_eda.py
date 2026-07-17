"""
Execution script to run Step 2 (EDA) on the ingested local metadata.
"""

import os
import pandas as pd
from src.config import RAW_DATA_DIR
from src.eda_helpers import scan_for_corrupted_images

def execute_eda():
    metadata_path = os.path.join(os.path.dirname(RAW_DATA_DIR), "tumor_metadata_fallback.parquet")
    
    if not os.path.exists(metadata_path):
        print(f"Error: Metadata file not found at {metadata_path}. Run data ingestion first.")
        return
        
    # Load metadata
    df = pd.read_parquet(metadata_path)
    
    print("=" * 60)
    print("STEP 2: EXPLORATORY DATA ANALYSIS (EDA) RESULTS")
    print("=" * 60)
    
    # 1. Row counts & shape
    print(f"Total MRI Scans Logged: {len(df)}")
    print(f"Metadata Columns: {list(df.columns)}")
    print("-" * 60)
    
    # 2. Class Distribution
    print("Class Distribution:")
    dist = df['label'].value_counts()
    for label, count in dist.items():
        print(f" - {label.ljust(20)}: {count} images")
    print("-" * 60)
    
    # 3. Partition Splits
    print("Split Distribution:")
    splits = df['split'].value_counts()
    for split_name, count in splits.items():
        print(f" - {split_name.ljust(20)}: {count} images")
    print("-" * 60)
    
    # 4. Resolution Analysis
    print("Image Dimension Profiles:")
    resolutions = df['width'].astype(str) + "x" + df['height'].astype(str)
    res_counts = resolutions.value_counts()
    for res, count in res_counts.items():
        print(f" - Resolution {res.ljust(11)}: {count} images")
    print("-" * 60)
    
    # 5. Corruption Scan
    print("Scanning image files for corruption...")
    corrupt = scan_for_corrupted_images(RAW_DATA_DIR)
    if len(corrupt) == 0:
        print("Success: No corrupted or empty image files found in the dataset!")
    else:
        print(f"WARNING: Found {len(corrupt)} corrupted files:")
        for path, err in corrupt:
            print(f" - {os.path.basename(path)}: {err}")
            
    print("=" * 60)

if __name__ == "__main__":
    execute_eda()
