"""
Unit Test Suite for Brain Tumor Detection Pipelines.
Validates ingestion, preprocessing, models, and explainability utilities.
"""

import os
import unittest
import numpy as np
import tensorflow as tf
import shutil
import pandas as pd

from src.config import INPUT_SHAPE, NUM_CLASSES, CLASS_NAMES
from src.generate_mock_data import setup_mock_dataset
from src.data_ingestion import scan_raw_images
from src.preprocessing import build_tf_dataset
from src.models import build_custom_cnn
from src.explainability import get_gradcam_heatmap, find_last_conv_layer

class TestBrainTumorPipeline(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        """
        Creates a temporary mock raw dataset for unit testing.
        """
        cls.test_dir = os.path.join(os.path.dirname(__file__), "test_data_raw")
        os.makedirs(cls.test_dir, exist_ok=True)
        # Generate a small sample size for fast unit tests
        setup_mock_dataset(num_samples_per_class=3, output_dir=cls.test_dir)
        
    @classmethod
    def tearDownClass(cls):
        """
        Cleans up temporary data folders.
        """
        if os.path.exists(cls.test_dir):
            shutil.rmtree(cls.test_dir)
            
    def test_01_mock_data_generation(self):
        """
        Verifies that mock directories and images were successfully generated.
        """
        for name in CLASS_NAMES:
            class_path = os.path.join(self.test_dir, name)
            self.assertTrue(os.path.exists(class_path), f"Class directory {name} was not created.")
            images = os.listdir(class_path)
            self.assertEqual(len(images), 3, f"Expected 3 images, found {len(images)}")
            
    def test_02_metadata_scanning(self):
        """
        Verifies metadata parsing from file folders.
        """
        metadata = scan_raw_images(raw_dir=self.test_dir)
        self.assertEqual(len(metadata), len(CLASS_NAMES) * 3)
        
        df = pd.DataFrame(metadata)
        self.assertIn("image_path", df.columns)
        self.assertIn("label", df.columns)
        self.assertIn("file_size_bytes", df.columns)
        self.assertIn("width", df.columns)
        self.assertIn("split", df.columns)
        
    def test_03_tf_dataset_building(self):
        """
        Verifies that tf.data dataset compiles and streams correct tensor shapes.
        """
        metadata = scan_raw_images(raw_dir=self.test_dir)
        df = pd.DataFrame(metadata)
        
        # Build dataset with batch_size=2
        dataset = build_tf_dataset(df, shuffle=False, augment=False, batch_size=2)
        
        # Take one batch
        for imgs, lbls in dataset.take(1):
            img_shape = imgs.shape
            lbl_shape = lbls.shape
            
            # Batch size check
            self.assertEqual(img_shape[0], 2)
            # Image size check (height, width, channels)
            self.assertEqual(img_shape[1:], (224, 224, 3))
            # One-hot label size check
            self.assertEqual(lbl_shape[1], NUM_CLASSES)
            
    def test_04_cnn_construction(self):
        """
        Tests that custom CNN baseline initiates correctly and computes forward shapes.
        """
        model = build_custom_cnn(input_shape=INPUT_SHAPE, num_classes=NUM_CLASSES)
        self.assertEqual(model.output_shape, (None, NUM_CLASSES))
        self.assertEqual(model.name, "Custom_CNN")
        
    def test_05_gradcam_computations(self):
        """
        Verifies that Grad-CAM resolves conv layers and generates activation grids.
        """
        model = build_custom_cnn(input_shape=INPUT_SHAPE, num_classes=NUM_CLASSES)
        
        # Create a mock image batch: shape (1, 224, 224, 3)
        mock_input = np.random.rand(1, 224, 224, 3).astype(np.float32)
        
        last_conv = find_last_conv_layer(model)
        self.assertIsNotNone(last_conv)
        
        heatmap = get_gradcam_heatmap(mock_input, model, last_conv_layer_name=last_conv, pred_index=0)
        
        # Heatmap grid shape should match the feature map output dimension
        # (For Custom CNN, input is 224x224. Block 1 MaxPool -> 112x112. Block 2 MaxPool -> 56x56. Conv3 -> 56x56)
        self.assertEqual(heatmap.shape, (56, 56))
        # Values must be normalized to range [0, 1]
        self.assertTrue(np.all(heatmap >= 0.0))
        self.assertTrue(np.all(heatmap <= 1.0))

if __name__ == "__main__":
    unittest.main()
