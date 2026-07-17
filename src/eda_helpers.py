"""
EDA Helpers Module.
Provides visualization, resolution metrics, and corrupted image checking functions
for both Databricks and Streamlit.
"""

import os
from PIL import Image
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

def analyze_class_distribution(metadata_df):
    """
    Computes class distribution counts and returns a Plotly bar chart.
    Supports both Spark and Pandas DataFrames.
    """
    if not isinstance(metadata_df, pd.DataFrame):
        # Convert Spark DataFrame to Pandas for Plotly plotting
        df = metadata_df.toPandas()
    else:
        df = metadata_df

    counts = df['label'].value_counts().reset_index()
    counts.columns = ['Tumor Class', 'Scan Count']

    # Curated premium color palette
    colors = ['#1f77b4', '#aec7e8', '#ff7f0e', '#ffbb78']
    
    fig = px.bar(
        counts, 
        x='Tumor Class', 
        y='Scan Count',
        title="MRI Brain Scan Class Distribution",
        color='Tumor Class',
        color_discrete_sequence=colors,
        text_auto=True
    )
    fig.update_layout(
        template="plotly_dark",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        title_font_size=20,
        showlegend=False
    )
    return fig, counts

def analyze_image_resolutions(metadata_df):
    """
    Plots a scatter of image widths vs heights to inspect resolution uniformity.
    """
    if not isinstance(metadata_df, pd.DataFrame):
        df = metadata_df.toPandas()
    else:
        df = metadata_df
        
    df['Resolution'] = df['width'].astype(str) + "x" + df['height'].astype(str)
    
    fig = px.scatter(
        df,
        x='width',
        y='height',
        color='label',
        title="MRI Scan Image Dimensions (Width vs Height)",
        labels={'width': 'Image Width (px)', 'height': 'Image Height (px)'},
        hover_data=['image_path', 'Resolution']
    )
    fig.update_layout(
        template="plotly_dark",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        title_font_size=20
    )
    return fig

def scan_for_corrupted_images(raw_dir):
    """
    Scans raw directory for corrupted files that PIL cannot open or that have zero size.
    """
    corrupt_files = []
    
    for root, _, files in os.walk(raw_dir):
        for file in files:
            if not file.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
            path = os.path.join(root, file)
            # Check file size
            if os.path.getsize(path) == 0:
                corrupt_files.append((path, "Empty File (0 bytes)"))
                continue
            # Try to load image
            try:
                with Image.open(path) as img:
                    img.verify()
            except Exception as e:
                corrupt_files.append((path, f"Corrupted file stream: {str(e)}"))
                
    return corrupt_files

def get_sample_scans(metadata_df, num_samples=1):
    """
    Fetches one sample image path per class for display.
    """
    if not isinstance(metadata_df, pd.DataFrame):
        df = metadata_df.toPandas()
    else:
        df = metadata_df
        
    samples = {}
    for class_name in df['label'].unique():
        class_samples = df[df['label'] == class_name]
        if not class_samples.empty:
            path = class_samples.sample(1, random_state=42).iloc[0]['image_path']
            samples[class_name] = path
            
    return samples
