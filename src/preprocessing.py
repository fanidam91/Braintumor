"""
Preprocessing Module.
Builds highly optimized tf.data image processing pipelines with data augmentation,
caching, batch optimization, and prefetching.
"""

import tensorflow as tf
import numpy as np
import pandas as pd
from src.config import (
    IMAGE_SIZE, 
    BATCH_SIZE, 
    CLASS_NAMES, 
    NUM_CLASSES
)

# Keras data augmentation sequential block
augmentation_layers = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.15),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomTranslation(0.05, 0.05)
])

def load_and_preprocess_image(file_path, label, augment=False):
    """
    TensorFlow mapping function to load, resize, and normalize an MRI image.
    Optionally applies data augmentation.
    """
    # Load raw bytes
    img_bytes = tf.io.read_file(file_path)
    
    # Decode image (supports png and jpeg)
    image = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
    
    # Convert image tensor to float32
    image = tf.image.convert_image_dtype(image, tf.float32)
    
    # Resize to standard input dimensions
    image = tf.image.resize(image, IMAGE_SIZE)
    
    # Apply data augmentation if requested
    if augment:
        image = augmentation_layers(image)
        
    return image, label

def build_tf_dataset(df, shuffle=False, augment=False, batch_size=BATCH_SIZE):
    """
    Builds an optimized tf.data.Dataset pipeline from a pandas DataFrame of metadata.
    """
    # Extract file paths and integer labels
    paths = df['image_path'].values
    
    # Map label strings to class indices
    labels = df['label'].apply(lambda x: CLASS_NAMES.index(x)).values
    
    # One-hot encode the labels
    labels_one_hot = tf.keras.utils.to_categorical(labels, num_classes=NUM_CLASSES)
    
    # Create dataset from slices
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels_one_hot))
    
    # Shuffle metadata paths first if required
    if shuffle:
        dataset = dataset.shuffle(buffer_size=len(paths))
        
    # Map loading and preprocessing functions
    dataset = dataset.map(
        lambda path, lbl: load_and_preprocess_image(path, lbl, augment=augment),
        num_parallel_calls=tf.data.AUTOTUNE
    )
    
    # Configure caching, batching, and prefetching
    dataset = dataset.cache()
    if shuffle:
        dataset = dataset.shuffle(buffer_size=1000)
        
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)
    
    return dataset

def prepare_splits(metadata_df, batch_size=BATCH_SIZE):
    """
    Splits the metadata DataFrame and constructs tf.data datasets for train, val, and test.
    Supports Spark DataFrame input by converting to Pandas.
    """
    if not isinstance(metadata_df, pd.DataFrame):
        df = metadata_df.toPandas()
    else:
        df = metadata_df
        
    train_df = df[df['split'] == 'train'].reset_index(drop=True)
    val_df = df[df['split'] == 'val'].reset_index(drop=True)
    test_df = df[df['split'] == 'test'].reset_index(drop=True)
    
    print(f"Dataset Split Sizes - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    train_ds = build_tf_dataset(train_df, shuffle=True, augment=True, batch_size=batch_size)
    val_ds = build_tf_dataset(val_df, shuffle=False, augment=False, batch_size=batch_size)
    test_ds = build_tf_dataset(test_df, shuffle=False, augment=False, batch_size=batch_size)
    
    return train_ds, val_ds, test_ds
