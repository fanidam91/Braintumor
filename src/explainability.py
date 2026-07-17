"""
Explainability Module.
Implements Grad-CAM (Gradient-weighted Class Activation Mapping) to visualize
and validate spatial features predicting brain tumors.
"""

import numpy as np
import tensorflow as tf
import matplotlib.cm as cm
from PIL import Image

def find_last_conv_layer(model):
    """
    Scans the model layers backwards to find the last Conv2D layer.
    Handles nested models (like transfer learning models with sub-networks).
    """
    # First search main level
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
        # If it's a functional/sequential container (like the base_model inside a Transfer model)
        if hasattr(layer, 'layers'):
            for sub_layer in reversed(layer.layers):
                if isinstance(sub_layer, tf.keras.layers.Conv2D):
                    # We need the inner layer name and must be careful how we query it
                    return sub_layer.name
            
    # Fallback default names for known architectures
    name = model.name.lower()
    if "resnet" in name:
        return "conv5_block3_out"
    elif "mobilenet" in name:
        return "out_relu"
    elif "efficientnet" in name:
        return "top_activation"
        
    # Raise error if absolutely no conv layer is found
    raise ValueError("Could not automatically locate a Conv2D layer in the model architecture.")

def get_gradcam_heatmap(img_array, model, last_conv_layer_name=None, pred_index=None):
    """
    Computes a Grad-CAM heatmap for a given input image and model.
    """
    # Ensure the model has been called on the input to establish symbolic connections
    _ = model(img_array)
    
    # Locate conv layer if not provided
    if last_conv_layer_name is None:
        last_conv_layer_name = find_last_conv_layer(model)
        
    is_sequential = isinstance(model, tf.keras.Sequential)
    
    if is_sequential:
        # Sequential model: propagate inputs through layers manually inside GradientTape
        with tf.GradientTape() as tape:
            x = img_array
            conv_outputs = None
            for layer in model.layers:
                x = layer(x)
                if layer.name == last_conv_layer_name:
                    conv_outputs = x
                    tape.watch(conv_outputs)
            
            preds = x
            if pred_index is None:
                pred_index = tf.argmax(preds[0])
            class_channel = preds[:, pred_index]
            
        if conv_outputs is None:
            raise ValueError(f"Target convolutional layer '{last_conv_layer_name}' not found in sequential layers.")
            
        grads = tape.gradient(class_channel, conv_outputs)
        
    else:
        # Functional model: build a sub-model symbolically
        base_model = None
        for layer in model.layers:
            if hasattr(layer, 'layers') and any(l.name == last_conv_layer_name for l in layer.layers):
                base_model = layer
                break
                
        if base_model is not None:
            target_layer = base_model.get_layer(last_conv_layer_name)
            sub_grad_model = tf.keras.Model(
                inputs=base_model.inputs, 
                outputs=[target_layer.output, base_model.output]
            )
        else:
            target_layer = model.get_layer(last_conv_layer_name)
            sub_grad_model = tf.keras.Model(
                inputs=model.inputs, 
                outputs=[target_layer.output, model.output]
            )
            
        with tf.GradientTape() as tape:
            if base_model is not None:
                conv_outputs, base_outputs = sub_grad_model(img_array)
                x = base_outputs
                for layer in model.layers[model.layers.index(base_model)+1:]:
                    x = layer(x)
                preds = x
            else:
                conv_outputs, preds = sub_grad_model(img_array)
                
            if pred_index is None:
                pred_index = tf.argmax(preds[0])
            class_channel = preds[:, pred_index]
            
        grads = tape.gradient(class_channel, conv_outputs)

    # Pool gradients channel-wise (average intensity of gradients per channel)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Multiply each channel in the feature map by "how important it is" for the class
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # Apply ReLU (keep only features that positively contribute to predicted class score)
    heatmap = tf.maximum(heatmap, 0.0)
    
    # Normalize heatmap values to [0, 1]
    max_val = tf.reduce_max(heatmap)
    if max_val == 0.0:
        max_val = 1e-10
    heatmap = heatmap / max_val
    
    return heatmap.numpy()

def generate_gradcam_overlay(img_path, heatmap, alpha=0.4):
    """
    Loads the original image and overlays the Grad-CAM heatmap.
    """
    # Load original image
    img = Image.open(img_path).convert("RGB")
    img_size = img.size
    
    # Resize heatmap to match original image dimensions
    heatmap_resized = Image.fromarray(np.uint8(255 * heatmap)).resize(img_size)
    heatmap_resized = np.array(heatmap_resized)
    
    # Use jet colormap to colorize the grayscale heatmap
    colormap = cm.get_cmap("jet")
    
    # Colorize the heatmap
    colormap_colors = colormap(np.arange(256))[:, :3]
    colormap_heatmap = colormap_colors[heatmap_resized]
    
    # Convert colorized heatmap back to PIL image
    colormap_heatmap = Image.fromarray(np.uint8(255 * colormap_heatmap))
    
    # Blend the heatmap and original image
    overlay = Image.blend(img, colormap_heatmap, alpha)
    
    return overlay
