"""
Training & Evaluation Module.
Generates callbacks, manages model training, evaluates performance,
and logs metrics and interactive Plotly visualization charts to MLflow.
"""

import os
import tempfile
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import plotly.express as px
import plotly.graph_objects as go
import tensorflow as tf
import mlflow
from src.config import CLASS_NAMES, NUM_CLASSES

def get_training_callbacks(model_save_path, tensorboard_log_dir=None):
    """
    Creates EarlyStopping, ReduceLROnPlateau, and ModelCheckpoint callbacks.
    """
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=3,
            min_lr=1e-6,
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=model_save_path,
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        )
    ]
    
    if tensorboard_log_dir:
        callbacks.append(tf.keras.callbacks.TensorBoard(log_dir=tensorboard_log_dir))
        
    return callbacks

def generate_evaluation_plots(y_true, y_pred_probs):
    """
    Generates interactive Plotly figures for:
    1. Confusion Matrix
    2. Multi-class ROC Curve
    """
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true_indices = np.argmax(y_true, axis=1)
    
    # 1. Confusion Matrix
    cm = confusion_matrix(y_true_indices, y_pred)
    
    cm_fig = px.imshow(
        cm,
        x=CLASS_NAMES,
        y=CLASS_NAMES,
        labels=dict(x="Predicted Class", y="True Class", color="Count"),
        title="Confusion Matrix",
        text_auto=True,
        color_continuous_scale="Blues"
    )
    cm_fig.update_layout(
        template="plotly_dark",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    
    # 2. ROC Curve
    roc_fig = go.Figure()
    roc_fig.add_shape(
        type='line', line=dict(dash='dash', color='white', width=1),
        xaxis='x', yaxis='y',
        x0=0, y0=0, x1=1, y1=1
    )
    
    for i, class_name in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_true[:, i], y_pred_probs[:, i])
        roc_auc = auc(fpr, tpr)
        
        roc_fig.add_trace(go.Scatter(
            x=fpr, y=tpr,
            name=f"{class_name} (AUC = {roc_auc:.3f})",
            mode='lines'
        ))
        
    roc_fig.update_layout(
        xaxis=dict(title='False Positive Rate', gridcolor='rgba(255,255,255,0.1)'),
        yaxis=dict(title='True Positive Rate', gridcolor='rgba(255,255,255,0.1)'),
        title='One-vs-Rest ROC Curve',
        template="plotly_dark",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        legend=dict(x=0.6, y=0.1, bgcolor='rgba(0,0,0,0.5)')
    )
    
    return cm_fig, roc_fig

def evaluate_and_log_to_mlflow(model, test_dataset, run_name="evaluation"):
    """
    Evaluates the model on test dataset, computes metrics, and logs them along with Plotly charts to MLflow.
    """
    print("Starting evaluation on test dataset...")
    
    # Extract labels and predict probabilities
    y_true = []
    y_pred_probs = []
    
    for imgs, lbls in test_dataset:
        y_true.append(lbls.numpy())
        preds = model.predict(imgs)
        y_pred_probs.append(preds)
        
    y_true = np.concatenate(y_true, axis=0)
    y_pred_probs = np.concatenate(y_pred_probs, axis=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true_indices = np.argmax(y_true, axis=1)
    
    # Compute metrics using Classification Report
    report = classification_report(y_true_indices, y_pred, target_names=CLASS_NAMES, output_dict=True)
    
    # Extract overall metrics
    accuracy = report['accuracy']
    macro_precision = report['macro avg']['precision']
    macro_recall = report['macro avg']['recall']
    macro_f1 = report['macro avg']['f1-score']
    
    print(f"Test Accuracy: {accuracy:.4f} | F1-Score: {macro_f1:.4f}")
    
    # Generate Plots
    cm_fig, roc_fig = generate_evaluation_plots(y_true, y_pred_probs)
    
    # Log to MLflow
    mlflow.log_metric("test_accuracy", accuracy)
    mlflow.log_metric("test_precision", macro_precision)
    mlflow.log_metric("test_recall", macro_recall)
    mlflow.log_metric("test_f1", macro_f1)
    
    # Log per-class F1-scores
    for class_name in CLASS_NAMES:
        class_f1 = report[class_name]['f1-score']
        mlflow.log_metric(f"test_f1_{class_name}", class_f1)
        
    # Write charts to temporary HTML files and log as MLflow artifacts
    with tempfile.TemporaryDirectory() as tmp_dir:
        cm_path = os.path.join(tmp_dir, "confusion_matrix.html")
        roc_path = os.path.join(tmp_dir, "roc_curve.html")
        report_path = os.path.join(tmp_dir, "classification_report.csv")
        
        cm_fig.write_html(cm_path)
        roc_fig.write_html(roc_path)
        
        # Save CSV report
        pd.DataFrame(report).transpose().to_csv(report_path)
        
        mlflow.log_artifact(cm_path, "evaluation_plots")
        mlflow.log_artifact(roc_path, "evaluation_plots")
        mlflow.log_artifact(report_path, "evaluation_plots")
        
    return {
        "accuracy": accuracy,
        "precision": macro_precision,
        "recall": macro_recall,
        "f1": macro_f1,
        "report": report,
        "confusion_matrix_fig": cm_fig,
        "roc_curve_fig": roc_fig
    }
