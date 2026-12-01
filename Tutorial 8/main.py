from __future__ import annotations

import os
import sys
import argparse
import json
import time
from pathlib import Path

WORKSPACE_DIR = Path(__file__).resolve().parents[1]
SHARED_VENV_PYTHON = WORKSPACE_DIR / ".venv" / "Scripts" / "python.exe"
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

if (os.name == "nt" and not os.environ.get("TUTORIAL8_VENV_RELAUNCH")
        and SHARED_VENV_PYTHON.exists()
        and Path(sys.executable).resolve() != SHARED_VENV_PYTHON.resolve()):
    os.environ["TUTORIAL8_VENV_RELAUNCH"] = "1"
    os.execve(str(SHARED_VENV_PYTHON), [str(SHARED_VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]], os.environ)

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    FasterRCNN_ResNet50_FPN_V2_Weights,
    RetinaNet_ResNet50_FPN_V2_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
    fasterrcnn_resnet50_fpn_v2,
    retinanet_resnet50_fpn_v2,
)
from torchvision.transforms.functional import to_tensor
from tqdm.auto import tqdm

DEFAULT_IMAGE = Path(__file__).resolve().parent / "data" / "my_test_image.jpg"
COCO128_ROOT = Path(__file__).resolve().parent / "data" / "coco128"
COCO128_ANNOTATIONS = COCO128_ROOT / "instances_train2017.json"
COCO128_IMAGES = COCO128_ROOT / "images" / "train2017"


def get_device() -> torch.device:
    """Return CUDA when usable; otherwise fall back to CPU."""
    if torch.cuda.is_available():
        try:
            torch.cuda.current_device()
            device = torch.device("cuda")
            torch.zeros(1, device=device)
            return device
        except (RuntimeError, AssertionError) as error:
            tqdm.write(f"CUDA is unavailable for execution; falling back to CPU. Reason: {error}")
    tqdm.write("Using CPU: CUDA is not available or no usable CUDA device was detected.")
    return torch.device("cpu")


def get_backbones():
    return {
        "fasterrcnn_resnet50_fpn_v2": (
            fasterrcnn_resnet50_fpn_v2,
            FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
        ),
        "fasterrcnn_mobilenet_v3_large_fpn": (
            fasterrcnn_mobilenet_v3_large_fpn,
            FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT,
        ),
        "retinanet_resnet50_fpn_v2": (
            retinanet_resnet50_fpn_v2,
            RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT,
        ),
    }


def load_detector(backbone_name: str, device: torch.device, train_mode: bool = False):
    registry = get_backbones()
    if backbone_name not in registry:
        raise ValueError(f"Unknown backbone: {backbone_name}")

    builder, weights = registry[backbone_name]
    model = builder(weights=weights).to(device)
    model.train(train_mode)
    categories = list(weights.meta["categories"])
    return model, categories


@torch.inference_mode()
def detect_objects(image_path: str | Path, model, device: torch.device, threshold=0.5):
    path = Path(image_path)
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(f"Could not load image: {path}")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    prediction = model([to_tensor(rgb).to(device)])[0]
    boxes = prediction["boxes"].detach().cpu().numpy()
    labels = prediction["labels"].detach().cpu().numpy()
    scores = prediction["scores"].detach().cpu().numpy()
    keep = scores >= threshold
    return rgb, boxes[keep], labels[keep], scores[keep]


def display_detections(rgb, boxes, labels, scores, categories, threshold=0.5, save_path=None):
    vis = rgb.copy()
    for box, label_id, score in zip(boxes, labels, scores):
        if score < threshold:
            continue
        left, top, right, bottom = map(int, box)
        cv2.rectangle(vis, (left, top), (right, bottom), (0, 255, 0), 2)
        name = categories[label_id] if 0 <= label_id < len(categories) else str(label_id)
        text_y = max(top - 10, 20)
        cv2.putText(vis, f"{name}: {score:.2f}", (left, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    plt.figure(figsize=(12, 8))
    plt.imshow(vis)
    plt.axis("off")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        tqdm.write(f"Saved visualization: {save_path}")
    plt.show(block=False)
    plt.pause(0.001)
    plt.close()


class CocoDetectionDataset(Dataset):
    """COCO instances JSON plus an images directory."""

    def __init__(self, annotation_file: str | Path, image_dir: str | Path):
        self.image_dir = Path(image_dir)
        annotation_file = Path(annotation_file)
        with annotation_file.open("r", encoding="utf-8") as handle:
            coco = json.load(handle)

        category_ids = sorted(category["id"] for category in coco["categories"])
        self.category_map = {category_id: category_id for category_id in category_ids}
        annotations_by_image = {}
        for annotation in coco["annotations"]:
            annotations_by_image.setdefault(annotation["image_id"], []).append(annotation)

        self.samples = []
        for image in coco["images"]:
            image_path = self.image_dir / image["file_name"]
            annotations = annotations_by_image.get(image["id"], [])
            boxes = []
            labels = []
            for annotation in annotations:
                category_id = annotation["category_id"]
                if category_id not in self.category_map:
                    continue
                x, y, width, height = annotation["bbox"]
                boxes.append([x, y, x + width, y + height])
                labels.append(self.category_map[category_id])
            if boxes:
                self.samples.append({
                    "image_path": str(image_path),
                    "boxes": np.asarray(boxes, dtype=np.float32),
                    "labels": np.asarray(labels, dtype=np.int64),
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        bgr = cv2.imread(sample["image_path"])
        if bgr is None:
            raise FileNotFoundError(f"Could not load image: {sample['image_path']}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        target = {
            "boxes": torch.as_tensor(sample["boxes"], dtype=torch.float32),
            "labels": torch.as_tensor(sample["labels"], dtype=torch.int64),
        }
        return to_tensor(rgb), target


def detection_collate(batch):
    return tuple(zip(*batch))


@torch.inference_mode()
def evaluate_map_coco(annotation_file: str | Path, image_dir: str | Path,
                      backbone_name: str, device: torch.device,
                      score_threshold=0.05):
    from torchmetrics.detection.mean_ap import MeanAveragePrecision

    dataset = CocoDetectionDataset(annotation_file, image_dir)
    model, _ = load_detector(backbone_name, device, train_mode=False)
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")

    for sample in tqdm(dataset.samples, desc=f"Evaluating {backbone_name}", unit="image"):
        _, pred_boxes, pred_labels, pred_scores = detect_objects(
            sample["image_path"], model, device, threshold=score_threshold
        )
        preds = [{
            "boxes": torch.as_tensor(pred_boxes, dtype=torch.float32),
            "scores": torch.as_tensor(pred_scores, dtype=torch.float32),
            "labels": torch.as_tensor(pred_labels, dtype=torch.int64),
        }]
        targets = [{
            "boxes": torch.as_tensor(sample["boxes"], dtype=torch.float32),
            "labels": torch.as_tensor(sample["labels"], dtype=torch.int64),
        }]
        metric.update(preds, targets)

    results = metric.compute()
    return {
        "mAP (0.50:0.95)": float(results["map"]),
        "mAP@0.50": float(results["map_50"]),
        "mAP@0.75": float(results["map_75"]),
    }


def train_detector(annotation_file: str | Path, image_dir: str | Path,
                   backbone_name: str, device: torch.device, epochs=5,
                   batch_size=2, learning_rate=1e-4):
    dataset = CocoDetectionDataset(annotation_file, image_dir)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        collate_fn=detection_collate)
    model, _ = load_detector(backbone_name, device, train_mode=True)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
        weight_decay=1e-4,
    )

    history = []
    for epoch in tqdm(range(1, epochs + 1), desc="Epochs", unit="epoch"):
        model.train()
        running_loss = 0.0
        batch_bar = tqdm(loader, desc=f"Epoch {epoch}/{epochs}", unit="batch", leave=False)
        for images, targets in batch_bar:
            images = [image.to(device) for image in images]
            targets = [{key: value.to(device) for key, value in target.items()} for target in targets]
            optimizer.zero_grad(set_to_none=True)
            loss_dict = model(images, targets)
            loss = torch.stack([loss_value for loss_value in loss_dict.values()]).sum()
            loss.backward()
            optimizer.step()
            batch_loss = float(loss.detach().cpu())
            running_loss += batch_loss
            batch_bar.set_postfix(loss=f"{batch_loss:.4f}")

        average_loss = running_loss / max(len(loader), 1)
        history.append(average_loss)
        tqdm.write(f"Epoch {epoch}: average loss {average_loss:.4f}")

    output_dir = Path(__file__).resolve().parent
    checkpoint = output_dir / f"{backbone_name}_finetuned.pth"
    torch.save(model.state_dict(), checkpoint)
    tqdm.write(f"Saved checkpoint: {checkpoint}")
    return model, history


def run_pretrained_demo(image_path: Path, device: torch.device, save_dir: Path,
                        backbones: list[str]):
    save_dir.mkdir(parents=True, exist_ok=True)
    if not image_path.exists():
        raise FileNotFoundError(f"Could not find test image: {image_path}")

    for backbone_name in tqdm(backbones, desc="Backbones", unit="model"):
        model, categories = load_detector(backbone_name, device, train_mode=False)
        start = time.perf_counter()
        rgb, boxes, labels, scores = detect_objects(
            image_path, model, device, threshold=0.5
        )
        elapsed = (time.perf_counter() - start) * 1000
        tqdm.write(f"[{backbone_name}] Detections: {len(boxes)} | Inference: {elapsed:.1f} ms")
        display_detections(
            rgb, boxes, labels, scores, categories,
            threshold=0.5,
            save_path=save_dir / f"{backbone_name}_detections.png",
        )


def run_coco128_visual_demo(backbone_name: str, device: torch.device, save_dir: Path,
                            count: int = 5):
    model, categories = load_detector(backbone_name, device, train_mode=False)
    image_dir = COCO128_IMAGES
    image_paths = sorted(path for path in image_dir.glob("*.jpg") if path.is_file())[:count]
    if not image_paths:
        raise FileNotFoundError(f"No COCO128 images found in: {image_dir}")

    save_dir.mkdir(parents=True, exist_ok=True)
    for index, image_path in enumerate(tqdm(image_paths, desc="COCO128 visuals", unit="image"), 1):
        rgb, boxes, labels, scores = detect_objects(
            image_path, model, device, threshold=0.5
        )
        save_path = save_dir / f"pretrained_coco128_visual_{index}.png"
        display_detections(
            rgb, boxes, labels, scores, categories,
            threshold=0.5,
            save_path=save_path,
        )
        tqdm.write(f"Saved pretrained COCO128 visual: {save_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="PyTorch object detection tutorial")
    parser.add_argument("--mode", choices=["demo", "evaluate", "train", "all"], default="all")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--backbone", default="fasterrcnn_resnet50_fpn_v2")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    return parser.parse_args()


def main():
    args = parse_args()
    device = get_device()
    tqdm.write(f"Using device: {device}")

    backbones = list(get_backbones())

    if args.mode == "all":
        tqdm.write("\n=== Step 1: Pretrained image demo ===")
        run_pretrained_demo(args.image, device, args.output_dir, backbones)

        tqdm.write("\n=== Step 2: COCO128 mAP evaluation ===")
        if not COCO128_ANNOTATIONS.exists():
            raise FileNotFoundError(f"Missing COCO128 annotations: {COCO128_ANNOTATIONS}")
        if not COCO128_IMAGES.exists():
            raise FileNotFoundError(f"Missing COCO128 images: {COCO128_IMAGES}")

        results = evaluate_map_coco(
            COCO128_ANNOTATIONS,
            COCO128_IMAGES,
            args.backbone,
            device,
        )
        tqdm.write(json.dumps(results, indent=2))

        tqdm.write("\n=== Step 3: Pretrained COCO128 visuals ===")
        run_coco128_visual_demo(args.backbone, device, args.output_dir)
        return

    if args.mode == "demo":
        run_pretrained_demo(args.image, device, args.output_dir, backbones)
        return

    if args.annotations is None or args.images is None:
        raise ValueError("--annotations and --images are required for evaluate/train modes")

    if args.mode == "evaluate":
        results = evaluate_map_coco(
            args.annotations, args.images, args.backbone, device
        )
        tqdm.write(json.dumps(results, indent=2))
        return

    train_detector(
        args.annotations,
        args.images,
        args.backbone,
        device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )


if __name__ == "__main__":
    main()