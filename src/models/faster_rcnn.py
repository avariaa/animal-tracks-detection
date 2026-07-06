import json
import random
from pathlib import Path

import pandas as pd
import torch
import torchvision.transforms.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from tqdm import tqdm


DATASET_DIR = Path("data/animal-footprints-coco")
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "valid"

TRAIN_ANN = TRAIN_DIR / "_annotations.coco.json"
VAL_ANN = VAL_DIR / "_annotations.coco.json"

RESULTS_ROOT = Path(r"C:/Users/1/Desktop/vs/animal-tracks-detection/results/logs")
RESULTS_DIR = RESULTS_ROOT / "faster_rcnn_baseline"

EPOCHS = 10
BATCH_SIZE = 2
LR = 0.0005
SEED = 42


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class CocoDetectionDataset(Dataset):
    def __init__(self, images_dir, annotation_path, category_id_to_label=None):
        self.images_dir = Path(images_dir)

        with open(annotation_path, "r", encoding="utf-8") as f:
            coco = json.load(f)

        self.images = coco["images"]
        self.annotations = coco["annotations"]
        self.categories = coco["categories"]

        if category_id_to_label is None:
            category_ids = sorted(cat["id"] for cat in self.categories)
            self.category_id_to_label = {
                category_id: index + 1
                for index, category_id in enumerate(category_ids)
            }
        else:
            self.category_id_to_label = category_id_to_label

        self.image_id_to_annotations = {}

        for annotation in self.annotations:
            image_id = annotation["image_id"]

            if image_id not in self.image_id_to_annotations:
                self.image_id_to_annotations[image_id] = []

            self.image_id_to_annotations[image_id].append(annotation)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_info = self.images[index]
        image_id = image_info["id"]
        file_name = image_info["file_name"]

        image_path = self.images_dir / file_name
        image = Image.open(image_path).convert("RGB")
        image_tensor = F.to_tensor(image)

        boxes = []
        labels = []

        for annotation in self.image_id_to_annotations.get(image_id, []):
            x, y, w, h = annotation["bbox"]

            if w <= 0 or h <= 0:
                continue

            boxes.append([x, y, x + w, y + h])
            labels.append(self.category_id_to_label[annotation["category_id"]])

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([image_id], dtype=torch.int64),
        }

        return image_tensor, target


def collate_fn(batch):
    images = []
    targets = []

    for image, target in batch:
        images.append(image)
        targets.append(target)

    return images, targets


def create_faster_rcnn_model(num_classes):
    model = fasterrcnn_resnet50_fpn(weights="DEFAULT")

    in_features = model.roi_heads.box_predictor.cls_score.in_features

    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features,
        num_classes,
    )

    return model


def train_one_epoch(model, data_loader, optimizer, device, epoch):
    model.train()

    total_loss = 0.0

    progress_bar = tqdm(data_loader, desc=f"Epoch {epoch}/{EPOCHS}")

    for images, targets in progress_bar:
        images = [image.to(device) for image in images]

        targets = [
            {
                key: value.to(device)
                for key, value in target.items()
            }
            for target in targets
        ]

        loss_dict = model(images, targets)
        loss = sum(value for value in loss_dict.values())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        progress_bar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(data_loader)


def train_faster_rcnn():
    set_seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_dataset = CocoDetectionDataset(TRAIN_DIR, TRAIN_ANN)
    val_dataset = CocoDetectionDataset(
        VAL_DIR,
        VAL_ANN,
        category_id_to_label=train_dataset.category_id_to_label,
    )

    num_classes = len(train_dataset.category_id_to_label) + 1

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    model = create_faster_rcnn_model(num_classes)
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=0.0005,
    )

    rows = []

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            epoch,
        )

        row = {
            "epoch": epoch,
            "train/loss": train_loss,
            "lr": optimizer.param_groups[0]["lr"],
        }

        rows.append(row)

        pd.DataFrame(rows).to_csv(
            RESULTS_DIR / "results.csv",
            index=False,
        )

        torch.save(model.state_dict(), RESULTS_DIR / "last.pt")

        print(f"Epoch {epoch}: train_loss={train_loss:.4f}")

    torch.save(model.state_dict(), RESULTS_DIR / "best.pt")

    print("Training finished.")
    print("Results saved to:", RESULTS_DIR)


if __name__ == "__main__":
    train_faster_rcnn()