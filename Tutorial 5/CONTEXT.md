# Tutorial 5 Context

## Topic
Convolutional Neural Network (CNN) image classification on CIFAR-10.

## Relevant files
- `main.py`: PyTorch baseline and architecture comparison implementation.
- `Tutorial 5 CNN_Updated.pdf`: Requirements and task specification.
- `sample_images.png`, `training_comparison.png`, `architecture_comparison.png`, and `test_predictions.png`: Generated outputs.

## Framework decision
- Uses PyTorch and torchvision rather than TensorFlow/Keras.
- Uses the shared workspace `.venv`.

## Implementation status
- Replaced the empty starter with a complete baseline/experiment script.
- Loads CIFAR-10 with normalization.
- Visualizes 10 sample training images.
- Defines a reusable CNN with configurable convolution channels, kernel size, dense units, and dropout.
- Trains for 10 epochs per architecture.
- Evaluates test loss and test accuracy.
- Plots training/validation loss and accuracy.
- Compares baseline, wider, deeper, and larger-kernel architectures.
- Visualizes first-five test predictions from the best architecture.

## Dataset resolution update
- A partial official CIFAR-10 archive previously caused torchvision to continue attempting slow downloads.
- Downloaded a complete fallback CIFAR-10 image-folder archive using a faster source.
- Extracted 50,000 training images and 10,000 test images into `data/cifar10/train` and `data/cifar10/test`.
- Updated `get_data_loaders()` to prefer `datasets.ImageFolder` and only fall back to torchvision's built-in download if the extracted folders are unavailable.
- Smoke-tested loader: training size 50,000, test size 10,000, batch shape `(64, 3, 32, 32)`.

## Shared dataset storage
- CIFAR-10 is centralized under `.venv/data`.
- ImageFolder data: `.venv/data/cifar10/train` and `.venv/data/cifar10/test`.
- Official torchvision data: `.venv/data/cifar-10-batches-py`.
- `main.py` now loads the extracted shared dataset first and falls back to the shared torchvision cache.

## Known issues / next validation
- Four full architecture variants at 10 epochs may take substantial CPU time.
- Run all variants only when enough time is available; inspect one-epoch or reduced-batch behavior first if needed.
- The CIFAR-10 official partial archive should be removed if it remains after the fallback setup.

## Exact next steps
1. Run `main.py` with the shared `.venv`.
2. Inspect generated plots and test accuracies.
3. Record the best architecture and observed overfitting or underfitting behavior.
4. Update this file with completed results and recommendations.

## Progress reporting update
- Added an in-place text progress bar for training batches and evaluation batches.
- Progress updates every 25 batches and at the final batch of each phase.
- Existing epoch metrics remain unchanged.

## VS Code run fix
- `main.py` now detects when it was launched by Anaconda or another interpreter.
- Before importing PyTorch/Matplotlib, it re-launches itself with `.venv/Scripts/python.exe` and sets a marker to prevent repeated re-launches.
- Verified that launching through Anaconda reaches `Using device: cuda` instead of importing Matplotlib through Anaconda.

## Duplicate-run cleanup
- Previous verification runs left several Tutorial 5 Python processes alive; all matching `main.py` processes were stopped.
- Confirmed no Tutorial 5 Python process remains and the GPU has returned to idle.
- Replaced the old subprocess re-launch guard with `os.execve`, which replaces the wrong-interpreter process instead of creating a parent-and-child pair.

## Completed validation run
- Ran successfully with CUDA on NVIDIA GeForce RTX 4070 using the shared `.venv`.
- Trained all four architectures for 10 epochs.
- Final test accuracies:
  - Baseline: 77.90%
  - Wider: 78.95%
  - Deeper: 78.63%
  - Larger kernel: 74.75%
- Best architecture: wider, with test accuracy 78.95%.
- Generated `sample_images.png`, `training_comparison.png`, `architecture_comparison.png`, and `test_predictions.png` in the Tutorial 5 folder.
