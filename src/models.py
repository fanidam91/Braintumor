"""
Models Module.
Defines architectures for a Custom CNN from scratch, alongside ResNet50, MobileNetV2,
and EfficientNetB0 transfer learning architectures.
"""

import tensorflow as tf
from tensorflow.keras import layers, models

def build_custom_cnn(input_shape=(224, 224, 3), num_classes=4, dropout_rate=0.3, num_filters=32):
    """
    Constructs a convolutional neural network (CNN) from scratch as a baseline.
    """
    model = models.Sequential([
        # Input layer spec
        layers.Input(shape=input_shape),
        
        # Block 1
        layers.Conv2D(num_filters, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Block 2
        layers.Conv2D(num_filters * 2, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2),
        
        # Block 3
        layers.Conv2D(num_filters * 4, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),
        
        # Dense classification head
        layers.Flatten(),
        layers.Dense(256),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(dropout_rate),
        layers.Dense(num_classes, activation='softmax')
    ], name="Custom_CNN")
    
    return model

def _build_transfer_model(model_builder, model_name, input_shape=(224, 224, 3), num_classes=4, fine_tune=False, dropout_rate=0.3):
    """
    Generic helper to build transfer learning models with pre-trained weights.
    Falls back gracefully to uninitialized weights if there is no internet access.
    """
    try:
        # Attempt loading with pre-trained ImageNet weights
        base_model = model_builder(weights="imagenet", include_top=False, input_shape=input_shape)
        print(f"Loaded {model_name} with pre-trained ImageNet weights.")
    except Exception as e:
        print(f"Warning: Could not fetch pre-trained weights for {model_name} ({e}). Initializing with random weights.")
        base_model = model_builder(weights=None, include_top=False, input_shape=input_shape)
        
    base_model.trainable = fine_tune
    
    # Custom head for brain tumor 4-class classification
    inputs = layers.Input(shape=input_shape)
    x = base_model(inputs, training=fine_tune)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = models.Model(inputs=inputs, outputs=outputs, name=model_name)
    return model

def build_resnet50(input_shape=(224, 224, 3), num_classes=4, fine_tune=False, dropout_rate=0.3):
    """
    Constructs a ResNet50 model with custom classification head.
    """
    from tensorflow.keras.applications import ResNet50
    return _build_transfer_model(
        ResNet50, "ResNet50", input_shape, num_classes, fine_tune, dropout_rate
    )

def build_mobilenet_v2(input_shape=(224, 224, 3), num_classes=4, fine_tune=False, dropout_rate=0.3):
    """
    Constructs a MobileNetV2 model with custom classification head.
    """
    from tensorflow.keras.applications import MobileNetV2
    return _build_transfer_model(
        MobileNetV2, "MobileNetV2", input_shape, num_classes, fine_tune, dropout_rate
    )

def build_efficientnet_b0(input_shape=(224, 224, 3), num_classes=4, fine_tune=False, dropout_rate=0.3):
    """
    Constructs an EfficientNetB0 model with custom classification head.
    """
    from tensorflow.keras.applications import EfficientNetB0
    return _build_transfer_model(
        EfficientNetB0, "EfficientNetB0", input_shape, num_classes, fine_tune, dropout_rate
    )

def compile_model(model, learning_rate=1e-4, optimizer_name='adam'):
    """
    Compiles a model with chosen optimizer and learning rate.
    """
    if optimizer_name.lower() == 'adam':
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    elif optimizer_name.lower() == 'sgd':
        optimizer = tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
    else:
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model
