import json
from pathlib import Path

import cv2
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights

root = Path(__file__).resolve().parent
images_dir = root / "data" / "coco128" / "images" / "train2017"
labels_dir = root / "data" / "coco128" / "labels" / "train2017"
output_file = root / "data" / "coco128" / "instances_train2017.json"

categories = list(FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT.meta["categories"])
category_ids_by_name = {
    name.lower(): index
    for index, name in enumerate(categories)
    if name != "N/A"
}

yolo_names = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]

images = []
annotations = []
annotation_id = 1

for image_id, image_path in enumerate(sorted(images_dir.glob("*.jpg")), start=1):
    image = cv2.imread(str(image_path))
    if image is None:
        continue
    height, width = image.shape[:2]
    images.append({
        "id": image_id,
        "file_name": image_path.name,
        "width": width,
        "height": height,
    })

    label_path = labels_dir / f"{image_path.stem}.txt"
    if not label_path.exists():
        continue

    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        yolo_class_id = int(parts[0])
        center_x, center_y, box_width, box_height = map(float, parts[1:])
        name = yolo_names[yolo_class_id]
        if name == "tv":
            name = "TV"
        category_id = category_ids_by_name[name.lower()]

        x = (center_x - box_width / 2.0) * width
        y = (center_y - box_height / 2.0) * height
        w = box_width * width
        h = box_height * height
        annotations.append({
            "id": annotation_id,
            "image_id": image_id,
            "category_id": category_id,
            "bbox": [x, y, w, h],
            "area": w * h,
            "iscrowd": 0,
        })
        annotation_id += 1

used_category_ids = sorted({annotation["category_id"] for annotation in annotations})
coco_categories = [
    {"id": category_id, "name": categories[category_id], "supercategory": "object"}
    for category_id in used_category_ids
]

coco = {
    "images": images,
    "annotations": annotations,
    "categories": coco_categories,
}
output_file.write_text(json.dumps(coco, indent=2), encoding="utf-8")
print(f"Created {output_file}")
print(f"Images: {len(images)} | Annotations: {len(annotations)}")
