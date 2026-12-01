import os
import sys
import argparse
import json
from pathlib import Path

TUTORIAL_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = TUTORIAL_DIR.parent
SHARED_VENV_PYTHON = WORKSPACE_DIR / ".venv" / "Scripts" / "python.exe"
SHARED_DATA_DIR = WORKSPACE_DIR / ".venv" / "data"

print(f"Starting Tutorial 7 with Python: {sys.executable}", flush=True)

if sys.prefix == sys.base_prefix:
    print("Use the shared .venv Python interpreter for Tutorial 7.")

print("Loading Tutorial 7 libraries...", flush=True)

import matplotlib.pyplot as plt
print("Loaded matplotlib", flush=True)
import torch
print(f"Loaded torch {torch.__version__}; CUDA={torch.cuda.is_available()}", flush=True)
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms
print("Loaded torchvision", flush=True)

BATCH_SIZE = 64
SEED = 42
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


class CustomCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Dropout(0.25),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(128 * 4 * 4, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 10))

    def forward(self, inputs):
        return self.classifier(self.features(inputs))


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


def create_loaders():
    transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    SHARED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    full_train = datasets.CIFAR10(root=str(SHARED_DATA_DIR), train=True, download=False, transform=transform)
    test = datasets.CIFAR10(root=str(SHARED_DATA_DIR), train=False, download=False, transform=transform)
    train_size = len(full_train) - 5000
    train, validation = random_split(full_train, [train_size, 5000], generator=torch.Generator().manual_seed(SEED))
    return (
        DataLoader(train, batch_size=BATCH_SIZE, shuffle=True, num_workers=0),
        DataLoader(validation, batch_size=BATCH_SIZE, shuffle=False, num_workers=0),
        DataLoader(test, batch_size=BATCH_SIZE, shuffle=False, num_workers=0),
    )


def progress(current, total, phase):
    width = 30
    filled = int(width * current / total)
    print(f"\r{phase}: [{'█' * filled}{'░' * (width - filled)}] {current}/{total}", end="", flush=True)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train(); loss_sum = 0.0; correct = 0; total = 0
    for batch, (inputs, labels) in enumerate(loader, 1):
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward(); optimizer.step()
        loss_sum += loss.item() * inputs.size(0)
        correct += (outputs.argmax(1) == labels).sum().item(); total += labels.size(0)
        if batch % 20 == 0 or batch == len(loader): progress(batch, len(loader), "Training")
    print()
    return loss_sum / total, correct / total


def evaluate(model, loader, criterion, device):
    model.eval(); loss_sum = 0.0; correct = 0; total = 0
    with torch.no_grad():
        for batch, (inputs, labels) in enumerate(loader, 1):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs); loss = criterion(outputs, labels)
            loss_sum += loss.item() * inputs.size(0)
            correct += (outputs.argmax(1) == labels).sum().item(); total += labels.size(0)
            if batch % 20 == 0 or batch == len(loader): progress(batch, len(loader), "Evaluation")
    print()
    return loss_sum / total, correct / total


def build_model(name):
    if name == "custom_cnn":
        return CustomCNN(), 0.001, "all"
    if name == "vgg16_feature_extraction":
        model = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        for parameter in model.parameters(): parameter.requires_grad = False
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, 10)
        return model, 0.001, "classifier"
    if name == "resnet50_feature_extraction":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        for parameter in model.parameters(): parameter.requires_grad = False
        model.fc = nn.Linear(model.fc.in_features, 10)
        return model, 0.001, "classifier"
    if name == "vgg16_fine_tuning":
        model = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        for parameter in model.parameters(): parameter.requires_grad = False
        for name_vgg, parameter in model.features.named_parameters():
            if int(name_vgg.split(".")[0]) >= 24:
                parameter.requires_grad = True
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, 10)
        for parameter in model.classifier.parameters(): parameter.requires_grad = True
        return model, 0.0001, "partial"
    if name == "resnet50_fine_tuning":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        for parameter in model.parameters(): parameter.requires_grad = False
        model.fc = nn.Linear(model.fc.in_features, 10)
        for parameter in model.layer4.parameters(): parameter.requires_grad = True
        for parameter in model.fc.parameters(): parameter.requires_grad = True
        return model, 0.0001, "partial"
    raise ValueError(name)


def run_experiment(name, train_loader, validation_loader, test_loader, device, epochs, patience):
    set_seed(); model, learning_rate, strategy = build_model(name)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(filter(lambda parameter: parameter.requires_grad, model.parameters()), lr=learning_rate, weight_decay=1e-4)
    history = {"train_loss": [], "train_accuracy": [], "validation_loss": [], "validation_accuracy": []}
    best_validation_loss = float("inf"); wait = 0; best_state = None

    print(f"\nExperiment: {name} | strategy: {strategy} | learning rate: {learning_rate}")
    for epoch in range(1, epochs + 1):
        train_loss, train_accuracy = train_one_epoch(model, train_loader, criterion, optimizer, device)
        validation_loss, validation_accuracy = evaluate(model, validation_loader, criterion, device)
        history["train_loss"].append(train_loss); history["train_accuracy"].append(train_accuracy)
        history["validation_loss"].append(validation_loss); history["validation_accuracy"].append(validation_accuracy)
        print(f"Epoch {epoch}/{epochs} - train loss {train_loss:.4f}, train accuracy {train_accuracy:.4f}, validation loss {validation_loss:.4f}, validation accuracy {validation_accuracy:.4f}")
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss; wait = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at epoch {epoch}"); break

    if best_state is None: raise RuntimeError("No best model state was saved")
    model.load_state_dict(best_state)
    test_loss, test_accuracy = evaluate(model, test_loader, criterion, device)
    print(f"{name} test loss: {test_loss:.4f}, test accuracy: {test_accuracy:.4f}")
    torch.save(model.state_dict(), TUTORIAL_DIR / f"{name}.pth")
    return test_loss, test_accuracy, history


def plot_results(results, histories):
    names = list(results)
    accuracies = [results[name]["test_accuracy"] for name in names]
    figure, axes = plt.subplots(1, 2, figsize=(16, 6))
    bars = axes[0].bar(names, accuracies, color="#4C78A8")
    axes[0].set_ylim(0, 1); axes[0].set_ylabel("Test Accuracy"); axes[0].set_title("CIFAR-10 Strategy Comparison")
    axes[0].tick_params(axis="x", rotation=25); axes[0].grid(axis="y", alpha=0.3)
    for bar, accuracy in zip(bars, accuracies):
        axes[0].text(bar.get_x() + bar.get_width()/2, accuracy + 0.015, f"{accuracy:.2%}", ha="center")
    for name, history in histories.items():
        axes[1].plot(range(1, len(history["validation_accuracy"])+1), history["validation_accuracy"], marker="o", label=name)
    axes[1].set_title("Validation Accuracy"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy"); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    figure.tight_layout(); figure.savefig(TUTORIAL_DIR / "transfer_strategy_comparison.png", dpi=150, bbox_inches="tight"); plt.close(figure)


def save_report(results):
    best_name = max(results, key=lambda name: results[name]["test_accuracy"])
    lines = ["Tutorial 7: Feature Extraction vs. Fine-Tuning", "", "CIFAR-10 comparison:"]
    for name, result in results.items():
        lines.append(f"- {name}: test accuracy {result['test_accuracy']:.2%}, test loss {result['test_loss']:.4f}")
    lines += ["", f"Best strategy/model: {best_name}.", "", "Improvement recommendations:", "- Use a lower fine-tuning learning rate while preserving a larger learning rate for the replacement classifier.", "- Apply weight decay and dropout to reduce overfitting.", "- Use early stopping and cosine learning-rate scheduling.", "- Increase epochs only after validation curves are stable.", "- Experiment with unfreezing additional VGG or ResNet blocks."]
    (TUTORIAL_DIR / "transfer_strategy_report.txt").write_text("\n".join(lines), encoding="utf-8")
    (TUTORIAL_DIR / "transfer_strategy_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


def parse_arguments():
    parser = argparse.ArgumentParser(description="Tutorial 7 transfer-learning comparison")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--skip-custom", action="store_true")
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    set_seed(); device = get_device()
    if device.type == "cuda":
        print(f"Using device: {device} ({torch.cuda.get_device_name(device)})")
    else:
        print("Using device: cpu")
    train_loader, validation_loader, test_loader = create_loaders()
    names = ["vgg16_feature_extraction", "resnet50_feature_extraction", "vgg16_fine_tuning", "resnet50_fine_tuning"]
    if not arguments.skip_custom: names.insert(0, "custom_cnn")
    results = {}; histories = {}
    for name in names:
        test_loss, test_accuracy, history = run_experiment(name, train_loader, validation_loader, test_loader, device, arguments.epochs, arguments.patience)
        results[name] = {"test_loss": round(test_loss, 6), "test_accuracy": round(test_accuracy, 6)}
        histories[name] = history
    plot_results(results, histories); save_report(results)


if __name__ == "__main__":
    main()