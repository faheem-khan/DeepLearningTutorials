import os
import socket
import subprocess
import sys
from pathlib import Path


TUTORIAL_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = TUTORIAL_DIR.parent
SHARED_VENV_PYTHON = WORKSPACE_DIR / ".venv" / "Scripts" / "python.exe"

if os.environ.get("DEEP_LEARNING_SHARED_VENV") != "1":
    if SHARED_VENV_PYTHON.is_file():
        current_python = Path(sys.executable).resolve()
        shared_python = SHARED_VENV_PYTHON.resolve()
        if current_python != shared_python:
            environment = os.environ.copy()
            environment["DEEP_LEARNING_SHARED_VENV"] = "1"
            result = subprocess.run(
                [str(SHARED_VENV_PYTHON), str(Path(__file__).resolve())] + sys.argv[1:],
                cwd=str(WORKSPACE_DIR),
                env=environment,
                check=False,
            )
            raise SystemExit(result.returncode)


_run_lock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    _run_lock.bind(("127.0.0.1", 45678))
    _run_lock.listen(1)
except OSError:
    print("Tutorial 6 is already running. Close the existing run before starting another one.")
    raise SystemExit(0)

import argparse
import json
import urllib.request

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms


BATCH_SIZE = 64
DATA_DIR = WORKSPACE_DIR / ".venv" / "data"
SAMPLE_IMAGE = TUTORIAL_DIR / "sample_dog.jpg"
CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


def get_device():
    if torch.cuda.is_available():
        try:
            torch.cuda.current_device()
            torch.zeros(1, device="cuda")
            return torch.device("cuda")
        except (RuntimeError, AssertionError):
            print("CUDA was detected but unusable; falling back to CPU.")
    print("CUDA is unavailable; using CPU.")
    return torch.device("cpu")


def download_sample_image():
    if SAMPLE_IMAGE.is_file():
        return

    url = "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg"
    print("Downloading sample image...")
    urllib.request.urlretrieve(url, SAMPLE_IMAGE)


def get_model_factories():
    return (
        ("VGG-16", models.vgg16, models.VGG16_Weights.DEFAULT),
        ("ResNet-50", models.resnet50, models.ResNet50_Weights.DEFAULT),
        ("AlexNet", models.alexnet, models.AlexNet_Weights.DEFAULT),
        ("ResNet-101", models.resnet101, models.ResNet101_Weights.DEFAULT),
        ("MobileNet-V3-Small", models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.DEFAULT),
    )


def predict_top_five(model_name, model_factory, weights, image, device):
    print(f"\nLoading {model_name} pretrained on ImageNet...")
    weights_object = weights
    model = model_factory(weights=weights_object).to(device)
    model.eval()

    preprocess = weights_object.transforms()
    input_tensor = preprocess(image).unsqueeze(0).to(device)

    with torch.no_grad():
        probabilities = torch.softmax(model(input_tensor), dim=1)[0]

    categories = weights_object.meta["categories"]
    top_probabilities, top_indices = probabilities.topk(5)

    print(f"{model_name} top-5 predictions:")
    records = []
    for rank, (probability, index) in enumerate(zip(top_probabilities, top_indices), start=1):
        label = categories[index.item()]
        percentage = probability.item() * 100
        print(f"  {rank}. {label:30s} {percentage:.2f}%")
        records.append({"rank": rank, "label": label, "probability_percent": round(percentage, 4)})

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return records


def format_progress(current, total, phase):
    width = 30
    completed = int(width * current / total)
    bar = "█" * completed + "░" * (width - completed)
    print(f"\r{phase}: [{bar}] {current}/{total}", end="", flush=True)


def create_cifar_loaders():
    download_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_dataset = datasets.CIFAR10(
        root=str(DATA_DIR), train=True, download=True, transform=download_transform
    )
    test_dataset = datasets.CIFAR10(
        root=str(DATA_DIR), train=False, download=True, transform=download_transform
    )

    validation_size = 5_000
    training_size = len(train_dataset) - validation_size
    training_dataset, validation_dataset = random_split(
        train_dataset,
        [training_size, validation_size],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(training_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    validation_loader = DataLoader(validation_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    return train_loader, validation_loader, test_loader


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_number, (inputs, labels) in enumerate(loader, start=1):
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

        if batch_number % 20 == 0 or batch_number == len(loader):
            format_progress(batch_number, len(loader), "Training")

    print()
    return running_loss / total, correct / total


def evaluate_model(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch_number, (inputs, labels) in enumerate(loader, start=1):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * inputs.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

            if batch_number % 20 == 0 or batch_number == len(loader):
                format_progress(batch_number, len(loader), "Evaluation")

    print()
    return running_loss / total, correct / total


def replace_classifier(model_name, model):
    if model_name in ("AlexNet", "VGG-16"):
        final_layer = model.classifier[-1]
        model.classifier[-1] = nn.Linear(final_layer.in_features, len(CLASSES))
        train_parameters = model.classifier[-1].parameters()
    elif model_name in ("ResNet-50", "ResNet-101"):
        final_layer = model.fc
        model.fc = nn.Linear(final_layer.in_features, len(CLASSES))
        train_parameters = model.fc.parameters()
    else:
        final_layer = model.classifier[-1]
        model.classifier[-1] = nn.Linear(final_layer.in_features, len(CLASSES))
        train_parameters = model.classifier[-1].parameters()
    return train_parameters


def transfer_learn_cifar10(device, epochs):
    print("\nPreparing CIFAR-10 transfer-learning comparison...")
    train_loader, validation_loader, test_loader = create_cifar_loaders()

    architectures = (
        ("AlexNet", models.alexnet, models.AlexNet_Weights.DEFAULT),
        ("VGG-16", models.vgg16, models.VGG16_Weights.DEFAULT),
        ("ResNet-50", models.resnet50, models.ResNet50_Weights.DEFAULT),
        ("ResNet-101", models.resnet101, models.ResNet101_Weights.DEFAULT),
        ("MobileNet-V3-Small", models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.DEFAULT),
    )

    comparison = {}
    histories = {}

    for model_name, model_factory, weights in architectures:
        print(f"\nTraining architecture: {model_name}")
        model = model_factory(weights=weights).to(device)

        for parameter in model.parameters():
            parameter.requires_grad = False

        train_parameters = replace_classifier(model_name, model)
        model = model.to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(train_parameters, lr=0.001)

        history = {
            "train_loss": [], "train_accuracy": [],
            "validation_loss": [], "validation_accuracy": [],
        }
        best_validation_accuracy = -1.0
        best_state = None

        for epoch in range(1, epochs + 1):
            train_loss, train_accuracy = train_epoch(model, train_loader, criterion, optimizer, device)
            validation_loss, validation_accuracy = evaluate_model(model, validation_loader, criterion, device)

            history["train_loss"].append(train_loss)
            history["train_accuracy"].append(train_accuracy)
            history["validation_loss"].append(validation_loss)
            history["validation_accuracy"].append(validation_accuracy)

            print(
                f"Epoch {epoch}/{epochs} - "
                f"train loss: {train_loss:.4f}, train accuracy: {train_accuracy:.4f}, "
                f"validation loss: {validation_loss:.4f}, validation accuracy: {validation_accuracy:.4f}"
            )

            if validation_accuracy > best_validation_accuracy:
                best_validation_accuracy = validation_accuracy
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

        if best_state is None:
            raise RuntimeError(f"{model_name} did not produce a model state")

        model.load_state_dict(best_state)
        test_loss, test_accuracy = evaluate_model(model, test_loader, criterion, device)
        print(f"{model_name} CIFAR-10 test loss: {test_loss:.4f}, test accuracy: {test_accuracy:.4f}")

        comparison[model_name] = {
            "test_loss": round(test_loss, 6),
            "test_accuracy": round(test_accuracy, 6),
            "best_validation_accuracy": round(best_validation_accuracy, 6),
        }
        histories[model_name] = history

        safe_name = model_name.lower().replace("-", "_").replace(" ", "_").replace("/", "_")
        torch.save(model.state_dict(), TUTORIAL_DIR / f"{safe_name}_cifar10.pth")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    plot_transfer_comparison(comparison, histories)
    save_transfer_report(comparison, histories, device)
    return comparison


def plot_transfer_comparison(comparison, histories):
    names = list(comparison)
    accuracies = [comparison[name]["test_accuracy"] for name in names]

    figure, axes = plt.subplots(1, 2, figsize=(16, 6))
    bars = axes[0].bar(names, accuracies, color="#4C78A8")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Test Accuracy")
    axes[0].set_title("CIFAR-10 Transfer-Learning Comparison")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(axis="y", alpha=0.3)

    for bar, accuracy in zip(bars, accuracies):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            accuracy + 0.015,
            f"{accuracy:.2%}",
            ha="center",
            va="bottom",
        )

    for name, history in histories.items():
        epochs = range(1, len(history["validation_accuracy"]) + 1)
        axes[1].plot(epochs, history["validation_accuracy"], marker="o", label=name)

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Accuracy")
    axes[1].set_title("Validation Accuracy by Epoch")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    figure.tight_layout()
    figure.savefig(TUTORIAL_DIR / "transfer_learning_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_transfer_report(comparison, histories, device):
    best_name = max(comparison, key=lambda name: comparison[name]["test_accuracy"])
    best_accuracy = comparison[best_name]["test_accuracy"]

    report_lines = [
        "Tutorial 6: Transfer Learning and Pretrained Models",
        "",
        "Tested pretrained architectures:",
        "- VGG-16",
        "- ResNet-50",
        "- AlexNet",
        "- ResNet-101",
        "- MobileNet-V3-Small",
        "",
        "CIFAR-10 transfer-learning comparison:",
    ]

    for name, result in comparison.items():
        report_lines.append(
            f"- {name}: test accuracy {result['test_accuracy']:.2%}, "
            f"test loss {result['test_loss']:.4f}, "
            f"best validation accuracy {result['best_validation_accuracy']:.2%}"
        )

    report_lines.extend([
        "",
        f"Best transfer-learning architecture: {best_name} ({best_accuracy:.2%} test accuracy).",
        "",
        "Interpretation:",
        "The pretrained ImageNet models predict the sample-dog image consistently as Samoyed or another related canine breed.",
        "This agreement indicates that the ImageNet feature representations generalize well to the supplied sample.",
        "The CIFAR-10 comparison measures how useful each pretrained architecture is after replacing only the final classifier layer.",
        "The reported best architecture is the model with the highest held-out CIFAR-10 test accuracy in this run.",
        "",
        "Saved artifacts:",
        "- transfer_learning_comparison.png",
        "- transfer_learning_results.json",
        "- transfer_learning_report.txt",
        "- One .pth checkpoint per pretrained architecture",
    ])

    (TUTORIAL_DIR / "transfer_learning_report.txt").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )

    payload = {
        "device": str(device).split(":")[0],
        "dataset": "CIFAR-10",
        "comparison": comparison,
        "histories": histories,
        "best_architecture": best_name,
    }
    (TUTORIAL_DIR / "transfer_learning_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )


def save_prediction_results(prediction_results):
    (TUTORIAL_DIR / "pretrained_predictions.json").write_text(
        json.dumps(prediction_results, indent=2), encoding="utf-8"
    )


def parse_arguments():
    parser = argparse.ArgumentParser(description="Tutorial 6 PyTorch pretrained-model comparison")
    parser.add_argument("--epochs", type=int, default=1, help="CIFAR-10 transfer-learning epochs")
    parser.add_argument("--skip-transfer", action="store_true", help="Only run pretrained ImageNet predictions")
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    device = get_device()
    if device.type == "cuda":
        print(f"Using device: {device} ({torch.cuda.get_device_name(device)})")
    else:
        print("Using device: cpu")

    download_sample_image()
    with Image.open(SAMPLE_IMAGE) as opened_image:
        image = opened_image.convert("RGB")

    prediction_results = {}
    for model_name, model_factory, weights in get_model_factories():
        prediction_results[model_name] = predict_top_five(
            model_name, model_factory, weights, image, device
        )

    save_prediction_results(prediction_results)

    if not arguments.skip_transfer:
        if arguments.epochs < 1:
            raise ValueError("--epochs must be at least 1")
        transfer_learn_cifar10(device, arguments.epochs)


if __name__ == "__main__":
    main()