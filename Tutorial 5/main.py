import os
import sys

from pathlib import Path


TUTORIAL_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = TUTORIAL_DIR.parent
SHARED_VENV_PYTHON = WORKSPACE_DIR / ".venv" / "Scripts" / "python.exe"
SHARED_DATA_DIR = WORKSPACE_DIR / ".venv" / "data"

if os.environ.get("DEEP_LEARNING_SHARED_VENV") != "1":
    if SHARED_VENV_PYTHON.is_file():
        current_python = Path(sys.executable).resolve()
        shared_python = SHARED_VENV_PYTHON.resolve()
        if current_python != shared_python:
            environment = os.environ.copy()
            environment["DEEP_LEARNING_SHARED_VENV"] = "1"
            os.execve(
                str(SHARED_VENV_PYTHON),
                [str(SHARED_VENV_PYTHON), str(Path(__file__).resolve())],
                environment,
            )


import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


BATCH_SIZE = 64
EPOCHS = 10
SEED = 42
CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


class CNN(nn.Module):
    def __init__(self, conv_channels, kernel_size=3, dense_units=256, dropout=0.25):
        super().__init__()
        padding = kernel_size // 2
        convolution_layers = []
        input_channels = 3

        for output_channels in conv_channels:
            convolution_layers.extend([
                nn.Conv2d(input_channels, output_channels, kernel_size=kernel_size, padding=padding),
                nn.ReLU(),
                nn.Conv2d(output_channels, output_channels, kernel_size=kernel_size, padding=padding),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2),
                nn.Dropout(dropout),
            ])
            input_channels = output_channels

        self.features = nn.Sequential(*convolution_layers)

        spatial_size = 32
        for _ in conv_channels:
            spatial_size //= 2

        if spatial_size < 1:
            spatial_size = 1

        self.flatten_size = conv_channels[-1] * spatial_size * spatial_size
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flatten_size, dense_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dense_units, 10),
        )

    def forward(self, inputs):
        features = self.features(inputs)
        return self.classifier(features)


def get_device():
    if torch.cuda.is_available():
        try:
            torch.cuda.current_device()
            torch.zeros(1, device="cuda")
            return torch.device("cuda")
        except (RuntimeError, AssertionError) as error:
            print(f"CUDA unusable; falling back to CPU: {error}")
    print("CUDA unavailable; using CPU.")
    return torch.device("cpu")


def set_seed(seed=SEED):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_data_loaders():
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])

    fallback_root = SHARED_DATA_DIR / "cifar10"

    if (fallback_root / "train").is_dir() and (fallback_root / "test").is_dir():
        train_dataset = datasets.ImageFolder(root=str(fallback_root / "train"), transform=transform)
        test_dataset = datasets.ImageFolder(root=str(fallback_root / "test"), transform=transform)
        print("Using shared extracted CIFAR-10 dataset")
    else:
        train_dataset = datasets.CIFAR10(
            root=str(SHARED_DATA_DIR), train=True, download=True, transform=transform
        )
        test_dataset = datasets.CIFAR10(
            root=str(SHARED_DATA_DIR), train=False, download=True, transform=transform
        )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    return train_dataset, test_dataset, train_loader, test_loader


def visualize_samples(train_dataset):
    figure, axes = plt.subplots(2, 5, figsize=(12, 5))
    mean = torch.tensor((0.4914, 0.4822, 0.4465)).view(3, 1, 1)
    std = torch.tensor((0.2470, 0.2435, 0.2616)).view(3, 1, 1)

    for axis, index in zip(axes.flat, range(10)):
        image, label = train_dataset[index]
        image = (image * std + mean).clamp(0, 1)
        axis.imshow(image.permute(1, 2, 0).numpy())
        axis.set_title(CLASSES[label])
        axis.axis("off")

    figure.suptitle("CIFAR-10 Sample Images")
    figure.tight_layout()
    figure.savefig(TUTORIAL_DIR / "sample_images.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


def format_batch_progress(current, total, phase):
    width = 30
    completed = int(width * current / total)
    bar = "█" * completed + "░" * (width - completed)
    print(f"\r{phase}: [{bar}] {current}/{total}", end="", flush=True)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    total_batches = len(loader)

    for batch_number, (inputs, labels) in enumerate(loader, start=1):
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        if batch_number % 25 == 0 or batch_number == total_batches:
            format_batch_progress(batch_number, total_batches, "Training")

    print()
    return running_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    total_batches = len(loader)

    with torch.no_grad():
        for batch_number, (inputs, labels) in enumerate(loader, start=1):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * inputs.size(0)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            if batch_number % 25 == 0 or batch_number == total_batches:
                format_batch_progress(batch_number, total_batches, "Evaluation")

    print()
    return running_loss / total, correct / total


def plot_training_history(histories):
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))

    for name, history in histories.items():
        epochs = range(1, len(history["train_loss"]) + 1)
        axes[0].plot(epochs, history["train_loss"], label=f"{name} train")
        axes[0].plot(epochs, history["validation_loss"], linestyle="--", label=f"{name} validation")
        axes[1].plot(epochs, history["train_accuracy"], label=f"{name} train")
        axes[1].plot(epochs, history["validation_accuracy"], linestyle="--", label=f"{name} validation")

    axes[0].set_title("Loss by Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Accuracy by Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    figure.tight_layout()
    figure.savefig(TUTORIAL_DIR / "training_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_test_comparison(results):
    names = list(results)
    accuracies = [results[name] for name in names]

    figure, axis = plt.subplots(figsize=(8, 5))
    bars = axis.bar(names, accuracies, color="#4C78A8")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Test Accuracy")
    axis.set_title("CNN Architecture Comparison")
    axis.grid(axis="y", alpha=0.3)

    for bar, accuracy in zip(bars, accuracies):
        axis.text(bar.get_x() + bar.get_width() / 2, accuracy + 0.01,
                  f"{accuracy:.2%}", ha="center", va="bottom")

    figure.tight_layout()
    figure.savefig(TUTORIAL_DIR / "architecture_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


def visualize_predictions(model, test_dataset, test_loader, device):
    model.eval()
    mean = torch.tensor((0.4914, 0.4822, 0.4465)).view(3, 1, 1)
    std = torch.tensor((0.2470, 0.2435, 0.2616)).view(3, 1, 1)

    images = [test_dataset[index][0] for index in range(5)]
    labels = [test_dataset[index][1] for index in range(5)]
    batch = torch.stack(images).to(device)

    with torch.no_grad():
        predicted_labels = model(batch).argmax(dim=1).cpu().tolist()

    figure, axes = plt.subplots(1, 5, figsize=(15, 4))
    for axis, image, true_label, predicted_label in zip(axes, images, labels, predicted_labels):
        image = (image * std + mean).clamp(0, 1)
        axis.imshow(image.permute(1, 2, 0).numpy())
        axis.set_title(f"True: {CLASSES[true_label]}\nPred: {CLASSES[predicted_label]}")
        axis.axis("off")

    figure.suptitle("First Five Test Predictions")
    figure.tight_layout()
    figure.savefig(TUTORIAL_DIR / "test_predictions.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


def run_experiment(name, conv_channels, kernel_size, dense_units, dropout,
                   train_loader, test_loader, device):
    set_seed()
    model = CNN(conv_channels, kernel_size, dense_units, dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    history = {
        "train_loss": [], "train_accuracy": [],
        "validation_loss": [], "validation_accuracy": [],
    }

    print(f"\nTraining architecture: {name}")
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_accuracy = train_one_epoch(model, train_loader, criterion, optimizer, device)
        validation_loss, validation_accuracy = evaluate(model, test_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["validation_loss"].append(validation_loss)
        history["validation_accuracy"].append(validation_accuracy)

        print(
            f"Epoch {epoch}/{EPOCHS} - "
            f"train loss: {train_loss:.4f}, train accuracy: {train_accuracy:.4f}, "
            f"validation loss: {validation_loss:.4f}, validation accuracy: {validation_accuracy:.4f}"
        )

    test_loss, test_accuracy = evaluate(model, test_loader, criterion, device)
    print(f"{name} test loss: {test_loss:.4f}, test accuracy: {test_accuracy:.4f}")
    return model, history, test_accuracy


def main():
    set_seed()
    device = get_device()
    print(f"Using device: {device}")

    train_dataset, test_dataset, train_loader, test_loader = get_data_loaders()
    visualize_samples(train_dataset)

    architectures = {
        "baseline": ((32, 64), 3, 256, 0.25),
        "wider": ((64, 128), 3, 512, 0.25),
        "deeper": ((32, 64, 128), 3, 256, 0.30),
        "larger_kernel": ((32, 64), 5, 256, 0.25),
    }

    histories = {}
    test_results = {}
    trained_models = {}

    for name, configuration in architectures.items():
        conv_channels, kernel_size, dense_units, dropout = configuration
        model, history, test_accuracy = run_experiment(
            name,
            conv_channels,
            kernel_size,
            dense_units,
            dropout,
            train_loader,
            test_loader,
            device,
        )
        histories[name] = history
        test_results[name] = test_accuracy
        trained_models[name] = model

    plot_training_history(histories)
    plot_test_comparison(test_results)

    best_name = ""
    best_accuracy = -1.0
    for name, accuracy in test_results.items():
        if float(accuracy) > best_accuracy:
            best_name = name
            best_accuracy = float(accuracy)

    best_model = trained_models[best_name]
    print(f"\nBest architecture: {best_name} with test accuracy {test_results[best_name]:.4f}")

    visualize_predictions(best_model, test_dataset, test_loader, device)

    print("\nSaved outputs:")
    print(TUTORIAL_DIR / "sample_images.png")
    print(TUTORIAL_DIR / "training_comparison.png")
    print(TUTORIAL_DIR / "architecture_comparison.png")
    print(TUTORIAL_DIR / "test_predictions.png")


if __name__ == "__main__":
    main()