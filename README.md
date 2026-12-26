# MNIST Handwritten Digit Classifier

A complete implementation of a neural network for classifying handwritten digits (0-9) using the MNIST dataset with TensorFlow 1.x.

## 📋 Project Overview

This project implements a fully connected neural network to classify images from the MNIST dataset, a collection of 70,000 grayscale images of handwritten digits (28x28 pixels). The model achieves high accuracy through systematic hyperparameter experimentation.

## 🎯 Key Features

- **Complete training pipeline** with data preprocessing, visualization, and evaluation
- **Hyperparameter experimentation** across:
  - Batch sizes (32, 100, 256, 512)
  - Hidden layer sizes (64, 128, 256, 512, 1024)
  - Number of layers (1 vs. 2 hidden layers)
  - Learning rates (0.1, 0.3, 0.5, 0.7, 1.0)
- **Misclassification analysis** showing where the model struggles
- **Visualization** of sample images and training data

## 📁 Files in This Repository

| File | Description |
|------|-------------|
| `mnist_classifier.py` | Main complete classifier with training, evaluation, and visualization |
| `experiment_batch.py` | Tests different batch sizes for training |
| `experiment_hidden.py` | Tests different numbers of hidden neurons |
| `experiment_layers.py` | Compares 1-layer vs. 2-layer architectures |
| `experiment_lr.py` | Tests different learning rates |
| `/screenshots/` | Contains screenshots of successful executions |

## 🚀 How to Run

### Prerequisites
- Python 3.x
- TensorFlow 1.x
- NumPy
- Matplotlib

### Installation
```bash
pip install tensorflow==1.15 numpy matplotlib

## Run the Main Classifier
python mnist_classifier.py
## Run Individual Experiments
python experiment_batch.py
python experiment_hidden.py
python experiment_layers.py
python experiment_lr.py

🏗️ Model Architecture
Input Layer: 784 nodes (28x28 flattened pixels)

Hidden Layer: 512 nodes (configurable) with ReLU activation

Output Layer: 10 nodes (one per digit) with softmax

Optimizer: Gradient Descent (learning rate 0.5, configurable)

Loss Function: Cross-entropy

📊 Results
Experiment	Best Configuration	Accuracy
Batch Size	100	~97-98%
Hidden Neurons	512	~97-98%
Learning Rate	0.5	~97-98%
Layers	1 hidden layer	~97-98%
Note: Actual results may vary slightly due to random initialization and data shuffling.


📚 What I Learned
This project demonstrated how:

Batch size affects training speed and convergence stability

Hidden layer size impacts model capacity and accuracy

Learning rate must be balanced to avoid overshooting minima

Network depth (number of layers) doesn't always improve performance on simple datasets like MNIST

🛠️ Technologies Used
TensorFlow 1.x - Deep learning framework

NumPy - Numerical computations

Matplotlib - Data visualization

MNIST Dataset - Standard handwriting recognition dataset

📝 Assignment Context
This project was completed as part of a coursework assignment to:

Build a neural network from scratch using TensorFlow

Understand hyperparameter tuning

Visualize model performance and errors

Experiment with different architectural choices

🤝 Contributing
This is a completed coursework project and is not open for contributions. However, feel free to fork and experiment!

## Limitations

- **Accuracy is measured on the test set only.** There is no validation split. The experiment scripts report test accuracy for every setting, so choosing a "best" batch size, width or learning rate from those numbers uses the test set for selection. The reported accuracy is therefore slightly optimistic.
- **Single runs, no seeds.** Each configuration is trained once with unseeded initialization and shuffling. Differences between settings of a few tenths of a percent, which is most of what the experiments show, are likely within run-to-run variation.
- **The results table is approximate.** "~97-98%" is a range, not a recorded measurement. The scripts print their results but nothing saves them, so the numbers in the screenshots are the only record.
- **Fixed budget.** Every experiment trains for 10 epochs, which favors settings that converge quickly (for example large learning rates) over ones that would win with longer training.
- **Weights start from a standard deviation of 1.** The `truncated_normal` initialization is not scaled to layer size, and plain gradient descent with learning rates up to 1.0 is used. The findings describe this setup, not fully-tuned networks.
- **Only fully connected networks.** No convolutional model is compared; ~97-98% is typical for this architecture and well short of what small CNNs reach on MNIST.
