# GM-GMM-Image-Classification

This repository implements image classification on the MNIST digit dataset using two probabilistic models:
- **Gaussian Model (GM)**
- **Gaussian Mixture Model (GMM)**

Both models are built from scratch in Python and are evaluated for their performance on handwritten digit recognition. Principal Component Analysis (PCA) is used for dimensionality reduction before classification.

---

## Features

- **Gaussian Classifier:** Models each digit class as a single multivariate normal distribution.
- **Gaussian Mixture Classifier:** Models each digit class using a Gaussian Mixture Model (GMM) trained via the Expectation-Maximization algorithm.
- **PCA Dimensionality Reduction:** Reduces input dimensions from 784 to 40 for efficient computation and improved performance.
- **Evaluation Metrics:** Accuracy, Precision, Recall, F1 Score per model.
- **Per-Class ROC Curve Calculation & Plotting:** Visual performance analysis for each digit class.
- **Comparison & Conclusion:** Summarizes the strengths of the models based on accuracy and ROC curves.

---

## Setup

### Requirements

- Python 3.x
- numpy
- matplotlib
- scikit-learn
- tensorflow (for loading MNIST dataset)
- scipy

Install dependencies:
```bash
pip install numpy matplotlib scikit-learn tensorflow scipy
```

### Data

The MNIST dataset is automatically loaded using TensorFlow:
```python
from tensorflow.keras.datasets import mnist
(X_train, y_train), (X_test, y_test) = mnist.load_data()
```

---

## Usage

The two models are implemented in the notebook `ML Assignment 1.ipynb`:

### 1. Gaussian Model (GM)

```python
Gaussianmodel = GaussianClassifier()

# Reduce dimensionality
X_train_pca, X_test_pca = Gaussianmodel.apply_pca(X_train, X_test, n_components=40)

# Train the model
gm_models = Gaussianmodel.train_gaussian_model(X_train_pca, y_train)

# Evaluate
gm_metrics = Gaussianmodel.evaluate(X_test_pca, y_test)
```

### 2. Gaussian Mixture Model (GMM)

```python
gmm_model = GMMClassifier()

# Apply PCA
X_train_pca, X_test_pca = gmm_model.apply_pca(X_train, X_test, n_components=40)

# Train one GMM for each digit (class)
gmm_models = gmm_model.train_per_class(X_train_pca, y_train, n_components=3, max_iter=30)

# Evaluate
gmm_metrics = gmm_model.evaluate(gmm_models, X_test_pca, y_test)
```

### 3. Plot Per-Class ROC Curves

```python
gm_Results = per_class_ROC(gm_models)
gmm_results = per_class_ROC(gmm_models)
```

---

## Results

**Test Accuracy (reported in notebook):**
- **Gaussian Model:** 96.26%
- **GMM:** 96.90%

*The GMM shows a modest improvement over the single-Gaussian model, especially for classes with more complex distributions, as observed in the ROC curves.*

---

## Contributing

Pull requests and suggestions are welcome! Fork the repo and submit your changes, or open an issue.

---

## Contact

For questions or collaboration, open an issue or contact the repository owner.

---

## References

- [MNIST Dataset](http://yann.lecun.com/exdb/mnist/)
- scikit-learn, TensorFlow, SciPy docs
