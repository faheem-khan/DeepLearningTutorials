# Tutorial 3 Context

## Topic
MNIST multilayer perceptron classification and comparison of SGD, RMSprop, and Adam.

## Current state
`MLP_MNIST.py` and `README.md` currently describe a TensorFlow/Keras implementation. The script trains three optimizers, evaluates the best validation-loss model, and saves `optimizer_comparison.png`.

## Framework rule
Use PyTorch for tutorial implementation unless the user explicitly requests another framework. Existing TensorFlow/Keras code should be migrated only when requested or when the tutorial is being rewritten.
