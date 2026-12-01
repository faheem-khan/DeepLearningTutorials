# Project Context: Custom Faster R-CNN in PyTorch (`Tutorial 8` — Custom Model)

## 1. Rules
- **PyTorch only** (`torch`, `torch.nn`, `torchvision.ops.MultiScaleRoIAlign`) + `tqdm.auto` + OpenCV + NumPy + Matplotlib. No TensorFlow or Keras.
- Do not introduce external datasets unless explicitly requested.
- Use `tqdm.auto.tqdm` for training loops and keep responses concise and token-efficient.

## 2. Custom Faster R-CNN Components
- `build_backbone(in_channels=3, channels=(64, 128, 256, 512), extra_convs_per_block=0)`: `3x3` Conv2d + ReLU + `MaxPool2d(2, 2)` between stages; adjust `channels` or `extra_convs_per_block` to change layer count.
- `CustomRPN(in_channels=512, num_anchors=9)`: `3x3` conv (512) + `1x1` `rpn_class` (`num_anchors * 2`, sigmoid) + `1x1` `rpn_bbox` (`num_anchors * 4`).
- `ROIPoolingLayer(pool_size=(7, 7))`: wraps `MultiScaleRoIAlign` over `{"0": feature_map}` to extract fixed `(7, 7)` ROI features.
- `CustomHeads(in_channels, num_classes, pool_size=(7, 7))`: `Flatten` -> `Linear(..., 1024)` + ReLU -> `classifier` (`num_classes`, softmax) and `bbox_regressor` (`num_classes * 4`).
- `CustomFasterRCNN`: returns `(rpn_class, rpn_bbox, classifier, bbox_regressor)`; `print_model_summary` prints model structure and parameter counts.

## 3. Metrics
- `calculate_iou(box1, box2)` over `[ymin, xmin, ymax, xmax]`.
- `calculate_precision_recall(pred_boxes, pred_scores, pred_labels, gt_boxes, gt_labels, iou_threshold=0.5)`.
- `calculate_ap(precisions, recalls)` and `calculate_map(predictions, ground_truths, num_classes, iou_threshold=0.5)`.

## 4. Implemented corrections
- Added verified CUDA/CPU fallback using a small tensor allocation.
- Added explicit COCO128 JSON loading and resized training samples.
- Added ROI-head training on 64 COCO128 samples for five epochs.
- Added 7×7 grid proposal testing and script-relative test-image loading.
- Added safe handling for missing or unreadable images.
- Validated successfully on CPU in the shared `.venv`.
- The RPN remains an educational output head; proposal generation and anchor matching are not yet a full production training pipeline.

## 5. Standard dataset mode
- The custom model automatically uses the downloaded standard COCO128 dataset.
- No custom 150-image labeling dataset is required.
- It trains on 64 COCO128 annotated images for five epochs by default.
- The default runtime targets roughly five minutes on CPU using 64 COCO128 images and five epochs.
- It saves training-loss, custom test, and one-plus-five COCO128 visualization images.

## 6. Completed proposal pipeline
- Generates 9-anchor grids for backbone feature-map locations.
- Matches anchors to COCO128 ground-truth boxes with positive/negative/ignored labels.
- Trains RPN objectness and Smooth L1 box regression losses.
- Decodes and clips proposal boxes, then applies torchvision NMS.
- Assigns proposals to ground-truth labels and targets.
- Trains ROI classification and per-class box regression together with RPN losses.

## 7. Final validation
- Added anchor generation and IoU matching.
- Added RPN classification and Smooth L1 box losses.
- Added proposal decoding, clipping, and NMS.
- Added ROI proposal-label assignment and per-class box-loss training.
- Added torchmetrics COCO128 mAP evaluation.