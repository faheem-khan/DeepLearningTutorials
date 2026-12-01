# Tutorial 6 Context

## Topic
Transfer learning and pretrained image classification using top-5 ImageNet predictions.

## Requirements from PDF
- Use PyTorch, not TensorFlow/Keras.
- Use pretrained VGG-16 and ResNet-50 models.
- Load and preprocess a local image for both architectures.
- Generate predictions with both models and display the top 5 ImageNet labels and probabilities.
- Interpret the prediction results.
- Experiment with additional pretrained architectures: AlexNet, ResNet-101, and MobileNet.
- Use transfer learning with an available local dataset or download an appropriate dataset.

## Relevant files
- `main.py`: Empty starter currently being used for implementation.
- `Tutorial 6 Transfer Learning_ Predicting using Pre Trained Models - Copy.pdf`: Tutorial specification.

## Implementation status
- `main.py` implemented with CUDA validation and automatic shared `.venv` re-launch.
- Downloads `dog.jpg` as a sample if no local image is available.
- Runs top-5 ImageNet predictions for VGG-16, ResNet-50, AlexNet, ResNet-101, and MobileNet-V3-Small.
- Downloads CIFAR-10 and fine-tunes MobileNet-V3-Small on the final classifier layer.
- Saves `mobilenet_v3_cifar10.pth` and `transfer_learning_comparison.png`.

## Framework decision
- Use the shared workspace `.venv`.
- Use PyTorch plus `torchvision` pretrained weights.

## Known decisions to verify
- Choose a source local image or download a sample image.
- Decide whether the requested dataset transfer-learning experiment should be classification on CIFAR-10 or another suitable dataset.
- Define consistent preprocessing per model and save any comparison output.

## Exact next steps
1. Inspect and confirm installed PyTorch/torchvision APIs in the shared `.venv`.
2. Implement pretrained top-5 prediction for VGG-16 and ResNet-50.
3. Add AlexNet, ResNet-101, and MobileNetV3 experiment support.
4. Implement a dataset-based transfer-learning training comparison.

## Runtime
- Default transfer-learning epochs: 3.
- Use `--skip-transfer` for prediction-only execution.
- Use `--epochs N` to set transfer-learning epochs.
- Requires CUDA; refuses to run CPU-only.

## Launch validation
- Fixed `main.py` to re-launch wrong-interpreter runs through `.venv/Scripts/python.exe`.
- Added a single-instance socket guard on port 45678 to prevent duplicate training runs.
- Verified an Anaconda launch completed through CUDA with exit code 0 in prediction-only mode.
- Verified VGG-16, ResNet-50, AlexNet, ResNet-101, and MobileNet-V3-Small all produced top-5 ImageNet predictions.
- No Tutorial 6 Python process remained after the successful test.

## Run usage
- VS Code Run button or Run and Debug: run `main.py` normally; wrong interpreters are re-launched through `.venv`.
- Prediction-only: pass `--skip-transfer`.
- Transfer learning: pass `--epochs 3` or another positive epoch count.

## Completed validation run
- Ran successfully on NVIDIA GeForce RTX 4070 with CUDA.
- Generated top-5 ImageNet predictions for VGG-16, ResNet-50, AlexNet, ResNet-101, and MobileNet-V3-Small.
- Completed one-epoch CIFAR-10 transfer-learning comparison for all five architectures.
- Test accuracies:
  - AlexNet: 79.97%
  - VGG-16: 82.07%
  - ResNet-50: 78.89%
  - ResNet-101: 83.63%
  - MobileNet-V3-Small: 81.07%
- Best architecture: ResNet-101 with 83.63% test accuracy.

## Generated artifacts
- `pretrained_predictions.json`
- `transfer_learning_results.json`
- `transfer_learning_report.txt`
- `transfer_learning_comparison.png`
- Architecture `.pth` checkpoints for all five models
- `sample_dog.jpg`

## Remaining optional work
- Increase `--epochs` for a more reliable model comparison.
- Run with a local custom image by replacing `sample_dog.jpg` or adding an image-path argument.

## Shared dataset storage
- CIFAR-10 is centralized under `.venv/data`.
- Official torchvision data: `.venv/data/cifar-10-batches-py`.
- `main.py` now uses `WORKSPACE_DIR/.venv/data` instead of `Tutorial 6/data`.
- Future datasets should use a named subfolder under `.venv/data` and remain outside individual tutorial folders.
