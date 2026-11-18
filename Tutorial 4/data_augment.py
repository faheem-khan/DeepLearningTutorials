from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image
import torch
from torchvision import transforms


def main():
    tutorial_dir = Path(__file__).resolve().parent
    input_path = tutorial_dir / "test.jpeg"
    output_dir = tutorial_dir / "augmented_samples"
    preview_path = tutorial_dir / "augmentation_preview.png"

    if not input_path.exists():
        raise FileNotFoundError(f"Input image not found: {input_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    augmentation = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomRotation(degrees=40),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.1, 0.1),
            scale=(0.8, 1.2),
            shear=20,
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(
            brightness=(0.5, 1.5),
            contrast=(0.8, 1.2),
            saturation=(0.8, 1.2),
        ),
    ])

    image = Image.open(input_path).convert("RGB")
    torch.manual_seed(42)

    generated = []
    for index in range(40):
        augmented = augmentation(image)
        augmented_path = output_dir / f"augmented_{index:02d}.jpeg"
        augmented.save(augmented_path, quality=95)
        generated.append(augmented)

    figure, axes = plt.subplots(5, 8, figsize=(16, 10))
    for axis, augmented in zip(axes.flat, generated):
        axis.imshow(augmented)
        axis.axis("off")

    figure.suptitle("PyTorch Image Augmentation Preview", fontsize=16)
    figure.tight_layout()
    figure.savefig(preview_path, dpi=150, bbox_inches="tight")
    plt.close(figure)

    print(f"Saved 40 augmented images to: {output_dir}")
    print(f"Saved preview to: {preview_path}")


if __name__ == "__main__":
    main()