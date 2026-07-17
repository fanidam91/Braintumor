# Technical Interview Questions & Answers - NeuroScan AI

This document provides answers to technical questions commonly asked in Machine Learning Engineering interviews regarding this project's architecture and Databricks execution.

---

## 1. Batch Prediction Performance & Caching
**Q: During distributed batch inference in PySpark, loading a deep learning model on every row or batch of a partition can cause severe out-of-memory (OOM) errors and slow down execution. How did you resolve this bottleneck?**

**A:** We resolved this by implementing executor-level model caching within the **PySpark Pandas UDF**.
- Instead of loading the TensorFlow model inside the row loop or inside every function call, we defined a singleton-style class `ModelLoader` with a class-level variable `_model`.
- When Spark executes the UDF, it runs Python worker processes on the executor nodes. The first batch processed by a worker loads the model from MLflow and caches it in memory.
- Subsequent batches processed by the same worker reuse the in-memory cached model, eliminating the heavy cost of loading the model weights (over 100MB+) repeatedly, saving massive IO overhead and preventing worker OOMs.

---

## 2. Grad-CAM Mathematics & Implementation
**Q: How does Grad-CAM work mathematically, and how did you implement it in TensorFlow?**

**A:** Grad-CAM (Gradient-weighted Class Activation Mapping) calculates which regions of an image are most important to a specific classification decision:
1. We compute the gradient of the score for class $c$ (denoted $y^c$) with respect to the feature map activations $A^k$ of the last convolutional layer: $\frac{\partial y^c}{\partial A^k}$.
2. We perform global average pooling over the width ($u$) and height ($v$) of the gradients to compute the neuron importance weights $\alpha_k^c$:
   $$\alpha_k^c = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial y^c}{\partial A_{i,j}^k}$$
3. We compute a weighted combination of forward activation maps and pass them through a ReLU function to keep only features that positively influence the target class:
   $$L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_{k} \alpha_k^c A^k\right)$$
4. In TensorFlow, we implemented this by building a sub-model that outputs both final predictions and the last convolutional layer's activation tensor. We wrapped this in a `tf.GradientTape` context, computed the gradients, pooled them using `tf.reduce_mean`, performed tensor multiplication, applied `tf.maximum(heatmap, 0.0)` for the ReLU operation, and normalized the output grid.

---

## 3. Delta Lake in ML Pipelines
**Q: Why store image metadata and predictions in Delta Lake tables rather than simple CSV or Parquet files?**

**A:** Delta Lake provides crucial reliability features for production ML pipelines:
- **ACID Transactions**: Ensures that failed pipeline writes are fully rolled back, preventing corrupted metadata from being read by training jobs.
- **Time Travel**: Allows us to query historical versions of `tumor_metadata` or `tumor_predictions` to reproduce specific training runs, audits, or track prediction drift.
- **Schema Enforcement**: Prevents corrupt or malformed inputs from breaking downstream jobs.
- **Merge Schema Capability**: If we add new metadata features (e.g. scanner manufacturer), Delta allows merging schemas without recreating the table.

---

## 4. Hyperopt parallelization
**Q: How did you scale hyperparameter tuning in Databricks, and what is the role of `SparkTrials`?**

**A:**
- Standard Hyperopt evaluates search spaces sequentially using `Trials`.
- In Databricks, we utilize `SparkTrials(parallelism=N)`. This wraps each Hyperopt evaluation inside a Spark job.
- Spark distributes the trial runs across the cluster executor nodes. For example, with `parallelism=2`, two distinct sets of hyperparameters are trained and evaluated in parallel on different nodes at the same time.
- MLflow automatically tracks all parent and nested child runs, allowing us to query and filter the trials directly in the Databricks MLflow UI.

---

## 5. Transfer Learning vs. Fine-Tuning
**Q: Describe the difference between the transfer learning stage and the fine-tuning stage for models like ResNet50.**

**A:**
- **Transfer Learning (Feature Extraction)**: We freeze all convolutional weights of the pre-trained model (`base_model.trainable = False`). Only the custom classification head weights are updated. This prevents the pre-trained weights from being destroyed by large initial gradient updates.
- **Fine-Tuning**: After training the classification head to converge, we unfreeze a portion or all of the pre-trained convolutional layers (`base_model.trainable = True`) and train the entire network with a very small learning rate (e.g. `1e-5`). This refines the high-level features of the pre-trained model to match the specific textures of brain MRI scans.
