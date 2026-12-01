from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import set_random_seed, to_categorical
from tensorflow.keras.optimizers import Adam, RMSprop, SGD

(X_train, y_train), (X_test, y_test) = mnist.load_data()

X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0

y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)

optimizers = {
    'SGD (lr=0.01)': SGD(),
    'RMSprop (lr=0.001)': RMSprop(),
    'Adam (lr=0.001)': Adam(),
}
models = {}
histories = {}

for name, optimizer in optimizers.items():
    print(f'\nTraining with {name}')
    set_random_seed(42)
    model = Sequential([
        Input(shape=(28, 28)),
        Flatten(),
        Dense(128, activation='relu'),
        Dense(64, activation='relu'),
        Dense(10, activation='softmax'),
    ])
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )
    history = model.fit(
        X_train,
        y_train,
        epochs=10,
        batch_size=32,
        validation_split=0.2,
        callbacks=[EarlyStopping(
            monitor='val_loss',
            patience=2,
            restore_best_weights=True,
        )],
        verbose=2,
    )
    models[name] = model
    histories[name] = history

    best_epoch = int(np.argmin(history.history['val_loss']))
    best_val_accuracy = history.history['val_accuracy'][best_epoch]
    best_val_loss = history.history['val_loss'][best_epoch]
    print(
        f'{name} validation accuracy at best-loss checkpoint: '
        f'{best_val_accuracy:.4f}; '
        f'validation loss: {best_val_loss:.4f}; epoch: {best_epoch + 1}'
    )

best_name = min(
    histories,
    key=lambda name: min(histories[name].history['val_loss']),
)
model = models[best_name]
print(f'\nUsing {best_name} for the final test evaluation.')
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f'Test Accuracy: {test_accuracy:.4f}')

figure, (accuracy_axis, loss_axis) = plt.subplots(1, 2, figsize=(15, 5))

for name, history in histories.items():
    epoch_numbers = range(1, len(history.history['accuracy']) + 1)
    accuracy_axis.plot(
        epoch_numbers,
        history.history['accuracy'],
        label=f'{name} train',
    )
    accuracy_axis.plot(
        epoch_numbers,
        history.history['val_accuracy'],
        linestyle='--',
        label=f'{name} validation',
    )
    loss_axis.plot(
        epoch_numbers,
        history.history['loss'],
        label=f'{name} train',
    )
    loss_axis.plot(
        epoch_numbers,
        history.history['val_loss'],
        linestyle='--',
        label=f'{name} validation',
    )

accuracy_axis.set_title('Accuracy by Epoch')
accuracy_axis.set_xlabel('Epoch')
accuracy_axis.set_ylabel('Accuracy')
accuracy_axis.legend()
accuracy_axis.grid(True, alpha=0.3)

loss_axis.set_title('Loss by Epoch')
loss_axis.set_xlabel('Epoch')
loss_axis.set_ylabel('Loss')
loss_axis.legend()
loss_axis.grid(True, alpha=0.3)

figure.tight_layout()
comparison_path = Path(__file__).with_name('optimizer_comparison.png')
figure.savefig(comparison_path, dpi=160)
print(f'Comparison graph saved to: {comparison_path}')
plt.show()

predictions = model.predict(X_test)

plt.figure(figsize=(5, 5))
plt.imshow(X_test[0], cmap='gray')
plt.title(f"True Label: {np.argmax(y_test[0])}, Predicted: {np.argmax(predictions[0])}")
plt.axis('off')
plt.show()

num_images = 9
plt.figure(figsize=(10, 10))
for i in range(num_images):
    plt.subplot(3, 3, i + 1)
    plt.imshow(X_test[i], cmap='gray')
    plt.title(f"True: {np.argmax(y_test[i])}, Predicted: {np.argmax(predictions[i])}")
    plt.axis('off')
plt.tight_layout()
plt.show()