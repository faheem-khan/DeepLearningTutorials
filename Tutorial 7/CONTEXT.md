# Tutorial 7 Context

## Topic
Compare feature extraction and fine-tuning transfer-learning strategies on CIFAR-10.

## PDF requirements
- Tutorial must use PyTorch, despite the original specification showing TensorFlow/Keras.
- Load and preprocess CIFAR-10 using the shared `.venv/data` dataset location.
- Implement feature extraction by freezing pretrained VGG-16 and replacing its classifier.
- Implement fine-tuning by freezing pretrained ResNet-50 initially, replacing its classifier, then unfreezing the last five ResNet-50 layers.
- Evaluate and compare feature-extraction and fine-tuned models.
- Improve fine-tuning using lower learning rates, overfitting prevention, early stopping, preprocessing choices, epochs, and more flexible layer selection.
- Additional task: feature extraction with ResNet-50, compared with a custom model and VGG-16.
- Additional task: fine-tuning with VGG-16 and feature extraction with ResNet-50.

## Relevant files
- `main.py`: Empty starter currently needing implementation.
- `Tutorial 7 Transfer Learning.pdf`: Tutorial specification.

## Implementation status
- PDF read and requirements extracted.
- No implementation yet.

## Framework decision
- Use PyTorch and torchvision with pretrained VGG-16 and ResNet-50 weights.
- Use RTX 4070 CUDA acceleration.
- Reuse CIFAR-10 from `.venv/data`.

## Implementation plan
1. Create shared preprocessing, loaders, and progress reporting.
2. Implement a custom baseline CNN.
3. Implement VGG-16 feature extraction.
4. Implement ResNet-50 feature extraction.
5. Implement VGG-16 fine-tuning.
6. Implement ResNet-50 fine-tuning with selective last-layer unfreezing.
7. Add early stopping, dropout/weight decay, and saved training curves.
8. Generate architecture/test accuracy comparison and a humanized report.
