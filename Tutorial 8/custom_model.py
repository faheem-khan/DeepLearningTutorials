from __future__ import annotations

import os
import json
from pathlib import Path

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import MultiScaleRoIAlign, nms
from torchvision.transforms.functional import to_tensor
from tqdm.auto import tqdm


def get_device() -> torch.device:
    if torch.cuda.is_available():
        try:
            torch.cuda.current_device()
            torch.zeros(1, device="cuda")
            return torch.device("cuda")
        except (RuntimeError, AssertionError) as error:
            tqdm.write(f"CUDA unusable; falling back to CPU: {error}")
    tqdm.write("CUDA unavailable; using CPU.")
    return torch.device("cpu")


# Step 2: Construct the Backbone (configurable number of conv/pool layers)
def build_backbone(
    in_channels: int = 3,
    channels: tuple[int, ...] = (64, 128, 256, 512),
    extra_convs_per_block: int = 0,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    curr_c = in_channels
    for idx, out_c in enumerate(channels):
        layers.append(nn.Conv2d(curr_c, out_c, kernel_size=3, padding=1))
        layers.append(nn.ReLU(inplace=True))
        for _ in range(extra_convs_per_block):
            layers.append(nn.Conv2d(out_c, out_c, kernel_size=3, padding=1))
            layers.append(nn.ReLU(inplace=True))
        if idx < len(channels) - 1:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        curr_c = out_c
    return nn.Sequential(*layers)


# Step 3: Constructing the Region Proposal Network (RPN)
class CustomRPN(nn.Module):
    def __init__(self, in_channels: int = 512, num_anchors: int = 9):
        super().__init__()
        self.rpn_conv = nn.Conv2d(in_channels, 512, kernel_size=3, padding=1)
        self.rpn_class = nn.Conv2d(512, num_anchors * 2, kernel_size=1)
        self.rpn_bbox = nn.Conv2d(512, num_anchors * 4, kernel_size=1)

    def forward(self, feature_map: torch.Tensor):
        h = F.relu(self.rpn_conv(feature_map), inplace=True)
        rpn_class = torch.sigmoid(self.rpn_class(h))
        rpn_bbox = self.rpn_bbox(h)
        return rpn_class, rpn_bbox


# Step 4: Implement the ROI Pooling Layer
class ROIPoolingLayer(nn.Module):
    def __init__(self, pool_size: tuple[int, int] = (7, 7), spatial_scale: float = 1.0):
        super().__init__()
        self.pool_size = pool_size
        self.spatial_scale = spatial_scale
        self.roi_align = MultiScaleRoIAlign(
            featmap_names=["0"],
            output_size=[pool_size[0], pool_size[1]],
            sampling_ratio=1,
        )

    def forward(
        self,
        feature_map: torch.Tensor,
        rois: list[torch.Tensor],
        image_shapes: list[tuple[int, int]],
    ) -> torch.Tensor:
        return self.roi_align({"0": feature_map}, rois, image_shapes)


# Step 5: Create Classification and Regression Heads
class CustomHeads(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, pool_size: tuple[int, int] = (7, 7)):
        super().__init__()
        flat_dim = in_channels * pool_size[0] * pool_size[1]
        self.fc = nn.Linear(flat_dim, 1024)
        self.classifier = nn.Linear(1024, num_classes)
        self.bbox_regressor = nn.Linear(1024, num_classes * 4)

    def forward(self, pooled_rois: torch.Tensor):
        flatten = torch.flatten(pooled_rois, start_dim=1)
        dense = F.relu(self.fc(flatten), inplace=True)
        classifier = F.softmax(self.classifier(dense), dim=-1)
        bbox_regressor = self.bbox_regressor(dense)
        return classifier, bbox_regressor


# Step 6: Assembling the Complete Faster R-CNN Model
class CustomFasterRCNN(nn.Module):
    def __init__(
        self,
        num_classes: int,
        backbone_channels: tuple[int, ...] = (64, 128, 256, 512),
        extra_convs_per_block: int = 0,
        num_anchors: int = 9,
        pool_size: tuple[int, int] = (7, 7),
    ):
        super().__init__()
        self.num_classes = num_classes
        self.backbone = build_backbone(
            in_channels=3,
            channels=backbone_channels,
            extra_convs_per_block=extra_convs_per_block,
        )
        self.rpn = CustomRPN(in_channels=backbone_channels[-1], num_anchors=num_anchors)
        self.roi_pooling = ROIPoolingLayer(pool_size=pool_size)
        self.heads = CustomHeads(
            in_channels=backbone_channels[-1],
            num_classes=num_classes,
            pool_size=pool_size,
        )

    def forward(self, images: list[torch.Tensor], rois: list[torch.Tensor]):
        batch_images = torch.stack(images, dim=0)
        image_shapes = [(img.shape[-2], img.shape[-1]) for img in images]
        feature_map = self.backbone(batch_images)
        rpn_class, rpn_bbox = self.rpn(feature_map)
        pooled_rois = self.roi_pooling(feature_map, rois, image_shapes)
        classifier, bbox_regressor = self.heads(pooled_rois)
        return rpn_class, rpn_bbox, classifier, bbox_regressor


# Step 7: Printing Summary of the Model
def print_model_summary(model: nn.Module):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(model)
    print(f"Total parameters: {total_params:,} | Trainable parameters: {trainable_params:,}")


# Step 8: Calculating IoU
def calculate_iou(box1, box2) -> float:
    ymin1, xmin1, ymax1, xmax1 = box1
    ymin2, xmin2, ymax2, xmax2 = box2

    inter_xmin = max(xmin1, xmin2)
    inter_ymin = max(ymin1, ymin2)
    inter_xmax = min(xmax1, xmax2)
    inter_ymax = min(ymax1, ymax2)

    inter_area = max(0.0, inter_xmax - inter_xmin) * max(0.0, inter_ymax - inter_ymin)
    area1 = max(0.0, xmax1 - xmin1) * max(0.0, ymax1 - ymin1)
    area2 = max(0.0, xmax2 - xmin2) * max(0.0, ymax2 - ymin2)
    union_area = area1 + area2 - inter_area
    return float(inter_area / union_area) if union_area != 0 else 0.0


# Step 9: Calculating Precision & Recall
def calculate_precision_recall(
    pred_boxes, pred_scores, pred_labels, gt_boxes, gt_labels, iou_threshold: float = 0.5
):
    tp, fp = 0, 0
    matched_gt = set()

    for i, pred_box in enumerate(pred_boxes):
        if pred_scores[i] < iou_threshold:
            continue

        best_iou = 0.0
        best_gt_index = -1
        for j, gt_box in enumerate(gt_boxes):
            if pred_labels[i] == gt_labels[j] and j not in matched_gt:
                iou = calculate_iou(pred_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_index = j

        if best_iou >= iou_threshold and best_gt_index >= 0:
            tp += 1
            matched_gt.add(best_gt_index)
        else:
            fp += 1

    fn = len(gt_boxes) - len(matched_gt)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return precision, recall


# Step 10: Calculating Average Precision & mAP
def calculate_ap(precisions, recalls) -> float:
    prec = [0.0] + list(precisions) + [0.0]
    rec = [0.0] + list(recalls) + [1.0]

    for i in range(len(prec) - 1, 0, -1):
        prec[i - 1] = max(prec[i - 1], prec[i])

    indices = [i for i in range(1, len(rec)) if rec[i] != rec[i - 1]]
    ap = sum((rec[i] - rec[i - 1]) * prec[i] for i in indices)
    return float(ap)


def calculate_map(predictions, ground_truths, num_classes: int, iou_threshold: float = 0.5) -> float:
    average_precisions = []
    for class_id in range(1, num_classes):
        all_precisions = []
        all_recalls = []
        for pred, gt in zip(predictions, ground_truths):
            pred_boxes = [b for i, b in enumerate(pred["boxes"]) if pred["labels"][i] == class_id]
            pred_scores = [s for i, s in enumerate(pred["scores"]) if pred["labels"][i] == class_id]
            gt_boxes = [b for i, b in enumerate(gt["boxes"]) if gt["labels"][i] == class_id]

            precision, recall = calculate_precision_recall(
                pred_boxes,
                pred_scores,
                [class_id] * len(pred_boxes),
                gt_boxes,
                [class_id] * len(gt_boxes),
                iou_threshold=iou_threshold,
            )
            all_precisions.append(precision)
            all_recalls.append(recall)

        ap = calculate_ap(all_precisions, all_recalls)
        average_precisions.append(ap)

    return float(np.mean(average_precisions)) if average_precisions else 0.0


def train_step_loop(
    model: CustomFasterRCNN,
    samples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    epochs: int = 3,
    lr: float = 3e-4,
    device: torch.device | None = None,
):
    device = device or get_device()
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    history: list[float] = []

    epoch_bar = tqdm(range(1, epochs + 1), desc="Epochs", unit="epoch")
    for epoch in epoch_bar:
        model.train()
        running_loss = 0.0
        item_bar = tqdm(samples, desc=f"Epoch {epoch}/{epochs}", unit="sample", leave=False)

        for img_tensor, rois, labels, gt_boxes in item_bar:
            img_d = img_tensor.to(device).unsqueeze(0)
            rois_d = rois.to(device)
            labels_d = labels.to(device)
            gt_boxes_d = gt_boxes.to(device)

            optimizer.zero_grad(set_to_none=True)

            feature_map = model.backbone(img_d)
            rpn_class, rpn_bbox = model.rpn(feature_map)
            feature_height, feature_width = feature_map.shape[-2], feature_map.shape[-1]
            stride = max(1, img_d.shape[-1] // feature_width)
            anchors = generate_anchors(feature_height, feature_width, stride=stride, device=device)

            rpn_class_flat = rpn_class[0].reshape(model.rpn.rpn_class.out_channels // 2, 2, feature_height, feature_width)
            rpn_class_flat = rpn_class_flat.permute(2, 3, 0, 1).reshape(-1, 2)
            rpn_bbox_flat = rpn_bbox[0].reshape(model.rpn.rpn_bbox.out_channels // 4, 4, feature_height, feature_width)
            rpn_bbox_flat = rpn_bbox_flat.permute(2, 3, 0, 1).reshape(-1, 4)

            anchors = anchors[:rpn_bbox_flat.shape[0]]
            anchor_labels, anchor_targets = match_anchors_to_targets(anchors, gt_boxes_d)
            valid = anchor_labels >= 0

            rpn_loss = F.cross_entropy(rpn_class_flat[valid], anchor_labels[valid])
            positive = anchor_labels == 1
            if positive.any():
                rpn_box_loss = F.smooth_l1_loss(rpn_bbox_flat[positive], anchor_targets[positive])
            else:
                rpn_box_loss = rpn_bbox_flat.sum() * 0.0

            decoded = decode_boxes(anchors, rpn_bbox_flat)
            decoded = decoded.clamp(min=0.0, max=float(img_d.shape[-1]))
            object_scores = rpn_class_flat[:, 1].sigmoid()
            keep = nms(decoded, object_scores, iou_threshold=0.7)[:64]
            proposals = torch.cat([decoded[keep], gt_boxes_d], dim=0)

            pooled_classifier, bbox_regressor = model.heads(
                model.roi_pooling(feature_map, [proposals], [(img_d.shape[-2], img_d.shape[-1])])
            )

            proposal_count = proposals.shape[0]
            proposal_labels = torch.zeros(proposal_count, dtype=torch.long, device=device)
            if gt_boxes_d.numel() > 0:
                proposal_ious = box_iou_xyxy(proposals, gt_boxes_d)
                proposal_gt_indices = proposal_ious.argmax(dim=1)
                proposal_best_ious = proposal_ious.max(dim=1).values
                foreground = proposal_best_ious >= 0.5
                proposal_labels[foreground] = labels_d[proposal_gt_indices[foreground]].clamp(min=0)

            roi_cls_loss = F.cross_entropy(pooled_classifier.clamp(min=1e-8).log(), proposal_labels)

            foreground = proposal_labels > 0
            if foreground.any():
                selected_rows = torch.nonzero(foreground, as_tuple=False).flatten()
                selected_labels = proposal_labels[foreground]
                proposal_gt_indices = box_iou_xyxy(proposals, gt_boxes_d).argmax(dim=1)[foreground]
                selected_targets = encode_boxes(proposals[foreground], gt_boxes_d[proposal_gt_indices])
                offsets = selected_labels.clamp(max=model.num_classes - 1) * 4
                selected_regression = torch.stack([
                    bbox_regressor[selected_rows, offsets + offset]
                    for offset in range(4)
                ], dim=1)
                roi_box_loss = F.smooth_l1_loss(selected_regression, selected_targets)
            else:
                roi_box_loss = bbox_regressor.sum() * 0.0

            loss = rpn_loss + rpn_box_loss + roi_cls_loss + roi_box_loss
            loss.backward()
            optimizer.step()

            batch_loss = float(loss.item())
            running_loss += batch_loss
            item_bar.set_postfix(loss=f"{batch_loss:.4f}")

        avg_loss = running_loss / max(len(samples), 1)
        history.append(avg_loss)
        epoch_bar.set_postfix(avg_loss=f"{avg_loss:.4f}")

    return history


def load_coco128_samples(max_samples: int = 64, target_size: tuple[int, int] = (224, 224)):
    tutorial_dir = Path(__file__).resolve().parent
    coco_root = tutorial_dir / "data" / "coco128"
    annotation_file = coco_root / "instances_train2017.json"
    image_dir = coco_root / "images" / "train2017"

    with annotation_file.open("r", encoding="utf-8") as handle:
        coco = json.load(handle)

    category_ids = {category["id"] for category in coco["categories"]}
    annotations_by_image = {}
    for annotation in coco["annotations"]:
        if annotation["category_id"] in category_ids:
            annotations_by_image.setdefault(annotation["image_id"], []).append(annotation)

    samples = []
    for image_record in coco["images"][:max_samples]:
        image_path = image_dir / image_record["file_name"]
        bgr = cv2.imread(str(image_path))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        original_height, original_width = rgb.shape[:2]
        resized = cv2.resize(rgb, target_size)
        scale_x = target_size[0] / original_width
        scale_y = target_size[1] / original_height

        rois = []
        labels = []
        gt_boxes = []
        for annotation in annotations_by_image.get(image_record["id"], []):
            x, y, width, height = annotation["bbox"]
            xmin = x * scale_x
            ymin = y * scale_y
            xmax = (x + width) * scale_x
            ymax = (y + height) * scale_y
            rois.append([xmin, ymin, xmax, ymax])
            gt_boxes.append([xmin, ymin, xmax, ymax])
            labels.append(annotation["category_id"])

        if rois:
            samples.append((
                to_tensor(resized),
                torch.as_tensor(rois, dtype=torch.float32),
                torch.as_tensor(labels, dtype=torch.int64),
                torch.as_tensor(gt_boxes, dtype=torch.float32),
            ))

    if not samples:
        raise FileNotFoundError("COCO128 annotations contain no usable images")
    return samples


def generate_grid_rois(width: int, height: int, grid_size: int = 7):
    rois = []
    for row in range(grid_size):
        top = int(row * height / grid_size)
        bottom = int((row + 1) * height / grid_size)
        for column in range(grid_size):
            left = int(column * width / grid_size)
            right = int((column + 1) * width / grid_size)
            rois.append([left, top, right, bottom])
    return torch.as_tensor(rois, dtype=torch.float32)


def box_iou_xyxy(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:
    if boxes_a.numel() == 0 or boxes_b.numel() == 0:
        return torch.zeros((boxes_a.shape[0], boxes_b.shape[0]), device=boxes_a.device)
    left = torch.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    top = torch.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    right = torch.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    bottom = torch.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = (right - left).clamp(min=0) * (bottom - top).clamp(min=0)
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]).clamp(min=0) * (boxes_a[:, 3] - boxes_a[:, 1]).clamp(min=0)
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]).clamp(min=0) * (boxes_b[:, 3] - boxes_b[:, 1]).clamp(min=0)
    return inter / (area_a[:, None] + area_b[None, :] - inter).clamp(min=1e-6)


def generate_anchors(height: int, width: int, stride: int = 16, device=None) -> torch.Tensor:
    device = device or torch.device("cpu")
    heights = torch.arange(height, device=device)
    widths = torch.arange(width, device=device)
    cy = (heights + 0.5) * stride
    cx = (widths + 0.5) * stride
    cx_grid, cy_grid = torch.meshgrid(cx, cy, indexing="xy")

    templates = (
        (128 * 0.5, 128 * 0.5),
        (128 * 0.5, 256 * 0.5),
        (256 * 0.5, 128 * 0.5),
        (256 * 1.0, 256 * 1.0),
        (256 * 1.0, 512 * 1.0),
        (512 * 1.0, 256 * 1.0),
        (256 * 2.0, 256 * 2.0),
        (256 * 2.0, 512 * 2.0),
        (512 * 2.0, 256 * 2.0),
    )
    anchors = []
    for half_height, half_width in templates:
        anchors.append(torch.stack([
            cx_grid - half_width,
            cy_grid - half_height,
            cx_grid + half_width,
            cy_grid + half_height,
        ], dim=-1).reshape(-1, 4))
    return torch.cat(anchors, dim=0)


def encode_boxes(proposals: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    px = (proposals[:, 0] + proposals[:, 2]) * 0.5
    py = (proposals[:, 1] + proposals[:, 3]) * 0.5
    pw = (proposals[:, 2] - proposals[:, 0]).clamp(min=1e-6)
    ph = (proposals[:, 3] - proposals[:, 1]).clamp(min=1e-6)
    tx = (targets[:, 0] + targets[:, 2]) * 0.5
    ty = (targets[:, 1] + targets[:, 3]) * 0.5
    tw = (targets[:, 2] - targets[:, 0]).clamp(min=1e-6)
    th = (targets[:, 3] - targets[:, 1]).clamp(min=1e-6)
    return torch.stack([
        (tx - px) / pw,
        (ty - py) / ph,
        torch.log(tw / pw),
        torch.log(th / ph),
    ], dim=1)


def decode_boxes(proposals: torch.Tensor, deltas: torch.Tensor) -> torch.Tensor:
    px = (proposals[:, 0] + proposals[:, 2]) * 0.5
    py = (proposals[:, 1] + proposals[:, 3]) * 0.5
    pw = (proposals[:, 2] - proposals[:, 0]).clamp(min=1e-6)
    ph = (proposals[:, 3] - proposals[:, 1]).clamp(min=1e-6)
    dx, dy, dw, dh = deltas[:, 0], deltas[:, 1], deltas[:, 2], deltas[:, 3]
    cx = px + dx * pw
    cy = py + dy * ph
    w = pw * torch.exp(dw.clamp(max=4.0))
    h = ph * torch.exp(dh.clamp(max=4.0))
    return torch.stack([cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5], dim=1)


def match_anchors_to_targets(anchors: torch.Tensor, gt_xyxy: torch.Tensor):
    labels = torch.full((anchors.shape[0],), -1, dtype=torch.long, device=anchors.device)
    if gt_xyxy.numel() == 0:
        return labels, torch.zeros((anchors.shape[0], 4), device=anchors.device)

    ious = box_iou_xyxy(anchors, gt_xyxy)
    matched_values, matched_indices = ious.max(dim=1)
    labels[matched_values >= 0.7] = 1
    labels[matched_values <= 0.3] = 0

    best_anchor_per_gt = ious.argmax(dim=0)
    labels[best_anchor_per_gt] = 1
    matched_gt = gt_xyxy[matched_indices]
    box_targets = torch.zeros((anchors.shape[0], 4), device=anchors.device)
    positive = labels == 1
    box_targets[positive] = encode_boxes(anchors[positive], matched_gt[positive])
    return labels, box_targets


@torch.inference_mode()
def evaluate_custom_coco128(model: CustomFasterRCNN, samples, device: torch.device):
    from torchmetrics.detection.mean_ap import MeanAveragePrecision

    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")
    model.eval()

    for img_tensor, _, gt_labels, gt_boxes in tqdm(samples, desc="Custom COCO128 mAP", unit="image"):
        img = img_tensor.to(device).unsqueeze(0)
        feature_map = model.backbone(img)
        rpn_class, rpn_bbox = model.rpn(feature_map)
        height, width = feature_map.shape[-2], feature_map.shape[-1]
        stride = max(1, img.shape[-1] // width)
        anchors = generate_anchors(height, width, stride=stride, device=device)

        rpn_class_flat = rpn_class[0].reshape(model.rpn.rpn_class.out_channels // 2, 2, height, width)
        rpn_class_flat = rpn_class_flat.permute(2, 3, 0, 1).reshape(-1, 2)
        rpn_bbox_flat = rpn_bbox[0].reshape(model.rpn.rpn_bbox.out_channels // 4, 4, height, width)
        rpn_bbox_flat = rpn_bbox_flat.permute(2, 3, 0, 1).reshape(-1, 4)
        anchors = anchors[:rpn_bbox_flat.shape[0]]

        proposals = decode_boxes(anchors, rpn_bbox_flat).clamp(min=0.0, max=float(img.shape[-1]))
        object_scores = rpn_class_flat[:, 1].sigmoid()
        keep = nms(proposals, object_scores, iou_threshold=0.7)[:64]
        proposals = proposals[keep]

        if proposals.numel() == 0:
            predictions = [{
                "boxes": torch.empty((0, 4), device=device),
                "scores": torch.empty((0,), device=device),
                "labels": torch.empty((0,), dtype=torch.int64, device=device),
            }]
        else:
            classifier, _ = model.heads(
                model.roi_pooling(feature_map, [proposals], [(img.shape[-2], img.shape[-1])])
            )
            scores, labels = classifier[:, 1:].max(dim=1)
            labels = labels + 1
            valid = labels > 0
            predictions = [{
                "boxes": proposals[valid],
                "scores": scores[valid],
                "labels": labels[valid].to(torch.int64),
            }]

        targets = [{
            "boxes": gt_boxes.to(device),
            "labels": gt_labels.to(device, dtype=torch.int64),
        }]
        metric.update(predictions, targets)

    results = metric.compute()
    return {
        "mAP (0.50:0.95)": float(results["map"]),
        "mAP@0.50": float(results["map_50"]),
        "mAP@0.75": float(results["map_75"]),
    }


@torch.inference_mode()
def visualize_coco128_result(model: CustomFasterRCNN, device: torch.device,
                             save_path: Path, image_index: int = 0,
                             score_threshold: float = 0.05):
    tutorial_dir = Path(__file__).resolve().parent
    coco_root = tutorial_dir / "data" / "coco128"
    annotation_file = coco_root / "instances_train2017.json"
    image_dir = coco_root / "images" / "train2017"

    with annotation_file.open("r", encoding="utf-8") as handle:
        coco = json.load(handle)

    if not coco["images"]:
        raise FileNotFoundError("COCO128 contains no images")

    image_record = coco["images"][image_index]
    image_path = image_dir / image_record["file_name"]
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (224, 224))
    img = to_tensor(resized).to(device).unsqueeze(0)

    feature_map = model.backbone(img)
    rpn_class, rpn_bbox = model.rpn(feature_map)
    height, width = feature_map.shape[-2], feature_map.shape[-1]
    stride = max(1, img.shape[-1] // width)
    anchors = generate_anchors(height, width, stride=stride, device=device)

    rpn_class_flat = rpn_class[0].reshape(model.rpn.rpn_class.out_channels // 2, 2, height, width)
    rpn_class_flat = rpn_class_flat.permute(2, 3, 0, 1).reshape(-1, 2)
    rpn_bbox_flat = rpn_bbox[0].reshape(model.rpn.rpn_bbox.out_channels // 4, 4, height, width)
    rpn_bbox_flat = rpn_bbox_flat.permute(2, 3, 0, 1).reshape(-1, 4)
    anchors = anchors[:rpn_bbox_flat.shape[0]]

    proposals = decode_boxes(anchors, rpn_bbox_flat).clamp(min=0.0, max=224.0)
    object_scores = rpn_class_flat[:, 1].sigmoid()
    keep = nms(proposals, object_scores, iou_threshold=0.7)[:64]
    proposals = proposals[keep]

    category_names = {category["id"]: category["name"] for category in coco["categories"]}
    vis = resized.copy()

    if proposals.numel() > 0:
        classifier, _ = model.heads(
            model.roi_pooling(feature_map, [proposals], [(224, 224)])
        )
        scores, relative_labels = classifier[:, 1:].max(dim=1)
        relative_labels = relative_labels + 1

        for box, score, label_id in zip(
            proposals.detach().cpu().numpy(),
            scores.detach().cpu().numpy(),
            relative_labels.detach().cpu().numpy(),
        ):
            if score < score_threshold:
                continue
            left, top, right, bottom = map(int, box)
            cv2.rectangle(vis, (left, top), (right, bottom), (0, 255, 0), 2)
            name = category_names.get(int(label_id), f"class {int(label_id)}")
            cv2.putText(vis, f"{name}: {score:.2f}", (left, max(top - 8, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 1)

    plt.figure(figsize=(8, 8))
    plt.imshow(vis)
    plt.axis("off")
    plt.title(f"Custom Faster R-CNN: COCO128 {image_record['file_name']}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    tqdm.write(f"Saved visual result: {save_path}")


if __name__ == "__main__":
    device = get_device()

    predictions = [
        {"boxes": [[0.1, 0.1, 0.4, 0.4], [0.5, 0.5, 0.8, 0.8]], "scores": [0.9, 0.7], "labels": [1, 2]}
    ]
    ground_truths = [
        {"boxes": [[0.12, 0.12, 0.42, 0.42], [0.5, 0.5, 0.8, 0.8]], "labels": [1, 2]}
    ]
    num_classes = 91
    mean_ap = calculate_map(predictions, ground_truths, num_classes)
    print(f"Mean Average Precision (MAP) sample: {mean_ap:.4f}")

    faster_rcnn = CustomFasterRCNN(
        num_classes=num_classes,
        backbone_channels=(64, 128, 256, 512),
        extra_convs_per_block=1,
        num_anchors=9,
        pool_size=(7, 7),
    ).to(device)
    print_model_summary(faster_rcnn)

    coco_samples = load_coco128_samples(max_samples=64)
    print(f"Using standard COCO128 dataset: {len(coco_samples)} annotated training images")

    history = train_step_loop(
        faster_rcnn,
        coco_samples,
        epochs=5,
        lr=3e-4,
        device=device,
    )
    print(f"COCO128 custom ROI-head training completed. Loss: {history[-1]:.4f}")

    tutorial_dir = Path(__file__).resolve().parent
    checkpoint_path = tutorial_dir / "custom_faster_rcnn_coco128.pth"
    torch.save(faster_rcnn.state_dict(), checkpoint_path)
    print(f"Saved custom model checkpoint: {checkpoint_path}")

    custom_map = evaluate_custom_coco128(faster_rcnn, coco_samples, device)
    print("Custom COCO128 mAP:")
    print(json.dumps(custom_map, indent=2))

    visualize_coco128_result(
        faster_rcnn,
        device,
        tutorial_dir / "custom_model_visual_result.png",
        image_index=0,
        score_threshold=0.05,
    )

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(history) + 1), history, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Average Loss")
    plt.title("Custom Faster R-CNN COCO128 Training")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(tutorial_dir / "custom_model_training_loss.png", dpi=150, bbox_inches="tight")
    plt.close()

    chosen_path = tutorial_dir / "data" / "my_test_image.jpg"
    if chosen_path.exists():
        bgr = cv2.imread(str(chosen_path))
        if bgr is None:
            raise FileNotFoundError(f"Could not load image: {chosen_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (224, 224))
        img_t = to_tensor(resized).to(device)
        grid_rois = generate_grid_rois(224, 224, grid_size=7).to(device)
        faster_rcnn.eval()
        with torch.inference_mode():
            _, _, cls_out, box_out = faster_rcnn([img_t], [grid_rois])
        scores, predicted_labels = cls_out.max(dim=-1)
        valid = predicted_labels > 0
        print(
            f"Tested {chosen_path.name}: {int(valid.sum())} proposals with non-background labels; "
            f"top predicted label={int(predicted_labels[scores.argmax()].item())}"
        )

        plt.figure(figsize=(6, 6))
        plt.imshow(resized)
        plt.title(f"Custom model test: {chosen_path.name}")
        plt.axis("off")
        plt.savefig(tutorial_dir / "custom_model_test.png", dpi=150, bbox_inches="tight")
        plt.close()

    for idx in range(5):
        visualize_coco128_result(
            faster_rcnn,
            device,
            save_path=tutorial_dir / f"coco128_visualization_{idx + 1}.png",
            image_index=idx,
            score_threshold=0.5,
        )
    print("Sample visualizations saved: coco128_visualization_1.png to 5.png")