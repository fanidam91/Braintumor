"""
Script to generate synthetic MRI scan images for brain tumor detection.
Draws a basic skull boundary, brain tissue region, and class-specific tumor structures,
allowing models to learn real spatial feature patterns for glioma, meningioma, and pituitary tumors.
"""

import os
import numpy as np
from PIL import Image, ImageDraw
import shutil
from src.config import RAW_DATA_DIR, CLASS_NAMES

def generate_synthetic_mri(class_name, img_size=(256, 256)):
    """
    Generates a single synthetic MRI scan image represented as a numpy array.
    """
    # Create black background
    img = Image.new("L", img_size, 0)
    draw = ImageDraw.Draw(img)
    
    # Draw skull (outer high-intensity ring)
    center = (img_size[0] // 2, img_size[1] // 2)
    outer_radius = int(img_size[0] * 0.4)
    inner_radius = int(img_size[0] * 0.38)
    
    draw.ellipse([center[0] - outer_radius, center[1] - outer_radius, 
                  center[0] + outer_radius, center[1] + outer_radius], fill=210)
    draw.ellipse([center[0] - inner_radius, center[1] - inner_radius, 
                  center[0] + inner_radius, center[1] + inner_radius], fill=0)
    
    # Draw brain matter (mid-intensity oval)
    brain_rx = int(img_size[0] * 0.34)
    brain_ry = int(img_size[1] * 0.36)
    draw.ellipse([center[0] - brain_rx, center[1] - brain_ry, 
                  center[0] + brain_rx, center[1] + brain_ry], fill=90)
    
    # Draw ventricles (two small butterfly shapes in the center)
    v_offset = int(img_size[0] * 0.05)
    draw.ellipse([center[0] - v_offset - 10, center[1] - 15, center[0] - v_offset + 5, center[1] + 15], fill=20)
    draw.ellipse([center[0] + v_offset - 5, center[1] - 15, center[0] + v_offset + 10, center[1] + 15], fill=20)
    
    # Convert to numpy array to add details and noise
    arr = np.array(img, dtype=np.float32)
    
    # Draw specific tumor features
    if class_name == "glioma_tumor":
        # Gliomas: large, irregular, fuzzy tumor in upper left
        ty, tx = np.ogrid[:img_size[0], :img_size[1]]
        dist_from_tumor = np.sqrt((tx - 95)**2 + (ty - 95)**2)
        tumor_mask = dist_from_tumor < 25
        arr[tumor_mask] = np.clip(arr[tumor_mask] + 120, 0, 255)
        # Fuzzy borders
        blur_mask = (dist_from_tumor >= 25) & (dist_from_tumor < 35)
        arr[blur_mask] = np.clip(arr[blur_mask] + (35 - dist_from_tumor[blur_mask]) * 12, 0, 255)
        
    elif class_name == "meningioma_tumor":
        # Meningiomas: bright, well-defined oval near the skull edge (dural-based)
        ty, tx = np.ogrid[:img_size[0], :img_size[1]]
        dist_from_tumor = np.sqrt(((tx - 170) / 0.8)**2 + ((ty - 128) / 1.2)**2)
        tumor_mask = dist_from_tumor < 18
        arr[tumor_mask] = np.clip(arr[tumor_mask] + 150, 0, 255)
        
    elif class_name == "pituitary_tumor":
        # Pituitary: small, very bright circular tumor near base of brain (lower center)
        ty, tx = np.ogrid[:img_size[0], :img_size[1]]
        dist_from_tumor = np.sqrt((tx - 128)**2 + (ty - 190)**2)
        tumor_mask = dist_from_tumor < 12
        arr[tumor_mask] = np.clip(arr[tumor_mask] + 160, 0, 255)
        
    # "no_tumor" gets no additions, staying normal brain tissue
    
    # Add Gaussian noise
    noise = np.random.normal(0, 8, img_size)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    
    return Image.fromarray(arr)

def setup_mock_dataset(num_samples_per_class=60, output_dir=RAW_DATA_DIR):
    """
    Creates directories and populates them with synthetic brain MRI images.
    """
    print(f"Initializing synthetic MRI dataset generation in: {output_dir}")
    if os.path.exists(output_dir):
        # Clean up existing files to ensure clean runs
        shutil.rmtree(output_dir)
        
    for class_name in CLASS_NAMES:
        class_path = os.path.join(output_dir, class_name)
        os.makedirs(class_path, exist_ok=True)
        
        print(f"Generating {num_samples_per_class} images for class '{class_name}'...")
        for i in range(num_samples_per_class):
            img = generate_synthetic_mri(class_name)
            img_path = os.path.join(class_path, f"{class_name}_{i:03d}.png")
            img.save(img_path)
            
    print("Synthetic dataset successfully created!")

if __name__ == "__main__":
    setup_mock_dataset()
