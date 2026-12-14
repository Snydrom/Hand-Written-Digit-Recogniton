# ✍️ Handwritten Digit Recognition with PyTorch (MNIST)

A beginner-friendly **Convolutional Neural Network (CNN)** built with **PyTorch** that recognizes handwritten digits (0–9) from the MNIST dataset.

This is a **learning project**. Its main goal is to understand the basics of machine learning, pattern recognition and convolutional neural networks by building a working model from start to finish, not to chase state-of-the-art accuracy.
---

## 📌 Table of Contents

- [Project Objectives](#-project-objectives)
- [About the Dataset](#-about-the-dataset)
- [Model Architecture](#-model-architecture)
- [Getting Started](#-getting-started)

---

## 🎯 Project Objectives

1. **Learn the machine learning workflow:** load data, preprocess it, build a model, train it, evaluate it and make predictions.
2. **Understand pattern recognition:** see how a model learns to tell digits apart from raw pixel values.
3. **Understand Convolutional Neural Networks:** learn how convolution, pooling and fully connected layers work together to pull useful features out of images.
4. **Get comfortable with PyTorch:** use `Dataset`, `DataLoader`, `nn.Module`, loss functions, optimizers and the training loop.
5. **Practice evaluating a model:** measure accuracy, read a confusion matrix and look at the digits the model gets wrong.

---

## 📊 About the Dataset

The [MNIST dataset](http://yann.lecun.com/exdb/mnist/) is a classic starting point for computer vision.

| Property        | Value                         |
|-----------------|-------------------------------|
| Training images | 60,000                        |
| Test images     | 10,000                        |
| Image size      | 28 × 28 pixels, grayscale     |
| Classes         | 10 (digits 0–9)               |

`torchvision.datasets.MNIST` downloads the dataset automatically the first time you run the code.

---

## 🧠 Model Architecture

A small CNN with two convolutional blocks followed by two fully connected layers:

```
Input (1 × 28 × 28)
   │
   ├── Conv2d(1 → 10, kernel 5×5)  → MaxPool(2×2) → ReLU                    → 10 × 12 × 12
   │
   ├── Conv2d(10 → 20, kernel 5×5) → Dropout2d → MaxPool(2×2) → ReLU        → 20 × 4 × 4
   │
   ├── Flatten                                                              → 320
   │
   ├── Linear(320 → 50) → ReLU → Dropout
   │
   └── Linear(50 → 10)                                                      
```

```python
class CNN(nn.Module):

    def __init__(self):
        super(CNN, self).__init__()

        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        self.conv2_drop = nn.Dropout2d()
        self.fc1 = nn.Linear(320, 50)
        self.fc2 = nn.Linear(50, 10)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x)), 2))
        x = x.view(-1, 320)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, training=self.training)
        x = self.fc2(x)
        return x
```

| Component           | What it does                                                                     |
|---------------------|----------------------------------------------------------------------------------|
| **Convolution**     | Slides small 5×5 filters over the image to find local patterns like edges and curves |
| **Max Pooling**     | Halves the size of the feature maps, keeping the strongest signals               |
| **ReLU**            | Adds non-linearity so the network can learn complex shapes                       |
| **Dropout2d**       | Randomly turns off whole feature maps during training to reduce overfitting      |
| **Fully Connected** | Combines the learned features to decide which digit it is                        |
| **Dropout**         | Randomly turns off neurons in the first fully connected layer (p = 0.5) during training |

**Training setup:**
- Loss function: `CrossEntropyLoss`
- Optimizer: `Adam` (learning rate `0.001`)
- Batch size: `100`
- Epochs: `10`

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or newer
- pip
- (Optional) A CUDA-capable GPU. The model also trains fine on a CPU.

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/Snydrom/Hand-Written-Digit-Recogniton.git
cd Hand-Written-Digit-Recogniton

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

### `requirements.txt`

```
torch
torchvision
matplotlib
numpy
```
