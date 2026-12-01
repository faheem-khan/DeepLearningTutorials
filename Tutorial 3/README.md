# Tutorial 3: MNIST Multilayer Perceptron

This tutorial trains a fully connected neural network to classify handwritten digits from the MNIST dataset. It also compares SGD, RMSprop, and Adam while keeping the model architecture and training data the same.

## Dataset

`mnist.load_data()` provides 70,000 grayscale images, each 28 × 28 pixels:

- 60,000 training images. The script reserves 20% (12,000 images) for validation, leaving 48,000 images for weight updates.
- 10,000 test images, used once after training to evaluate the optimizer selected using validation loss.

Pixel values are scaled to the range 0–1. Digit labels are converted to one-hot vectors with 10 entries, one for each class from 0 to 9.

## Model

The same model is trained for each optimizer:

| Layer | Output | Parameters |
|---|---:|---:|
| Flatten | 784 values | 0 |
| Dense, ReLU | 128 values | 100,480 |
| Dense, ReLU | 64 values | 8,256 |
| Dense, softmax | 10 class scores | 650 |
| **Total** | | **109,386** |

The output with the largest softmax probability is the model's predicted digit.

## Optimizer Comparison

All experiments use batch size 32, up to 10 epochs, the same validation split, and early stopping on validation loss. The random seed is reset before each run for a more consistent comparison. Each optimizer uses its default learning rate here:

| Optimizer | Learning rate |
|---|---:|
| SGD | 0.01 |
| RMSprop | 0.001 |
| Adam | 0.001 |

The script restores the weights from each run's lowest-validation-loss epoch. It selects the optimizer with the lowest validation loss, then evaluates that model on the held-out test set.

### Results from one run

| Optimizer | Validation accuracy at best-loss checkpoint | Validation loss |
|---|---:|---:|
| SGD | 96.03% | 0.1405 |
| RMSprop | 97.32% | 0.1078 |
| Adam | 97.25% | 0.1058 |

Adam had the lowest validation loss in this run and was selected for test evaluation, where it reached 97.45% accuracy. These are results from one run with the listed defaults, not a guarantee that the same optimizer will always perform best. A fairer optimizer search could tune the learning rate for each optimizer separately.

![Training and validation accuracy and loss by epoch for each optimizer](optimizer_comparison.png)

## Run

From the `Deep Learning` workspace root, run the script with the shared virtual environment:

```powershell
.\.venv\Scripts\python.exe ".\Tutorial 3\MLP_MNIST.py"
```

The script prints training and evaluation results, saves the comparison graph as `optimizer_comparison.png` in this folder, and displays example predictions when run in an interactive environment.
