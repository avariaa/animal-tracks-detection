import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torchvision.transforms.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from effdet import create_model


DATASET_DIR = Path("data/animal-footprints-coco")
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "valid"

TRAIN_ANN = TRAIN_DIR / "_annotations.coco.json"
VAL_ANN = VAL_DIR / "_annotations.coco.json"

RESULTS_ROOT = Path(r"C:/Users/1/Desktop/vs/animal-tracks-detection/results/logs")
RESULTS_DIR = RESULTS_ROOT / "efficientdet_d0_baseline"

EPOCHS = 50
BATCH_SIZE = 2
LR = 0.0005
WEIGHT_DECAY = 0.0005
SEED = 42
IMG_SIZE = 512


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

        original_width = image_info["width"]
        original_height = image_info["height"]

        scale_x = IMG_SIZE / original_width
        scale_y = IMG_SIZE / original_height

        image = image.resize((IMG_SIZE, IMG_SIZE))
        image_tensor = F.to_tensor(image)

        boxes = []
        labels = []

        for annotation in self.image_id_to_annotations.get(image_id, []):
            x, y, w, h = annotation["bbox"]

            if w <= 0 or h <= 0:
                continue

            x1 = x * scale_x
            y1 = y * scale_y
            x2 = (x + w) * scale_x
            y2 = (y + h) * scale_y

            if x2 <= x1 or y2 <= y1:
                continue

            boxes.append([x1, y1, x2, y2])
            labels.append(self.category_id_to_label[annotation["category_id"]])

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)

        target = {
            "bbox": boxes,
            "cls": labels,
            "img_size": torch.tensor([IMG_SIZE, IMG_SIZE], dtype=torch.float32),
            "img_scale": torch.tensor([1.0], dtype=torch.float32),
        }

        return image_tensor, target


def collate_fn(batch):
    images = []

    targets = {
        "bbox": [],
        "cls": [],
        "img_size": [],
        "img_scale": [],
        "label_num_positives": [],
    }

    max_boxes = 1

    for image, target in batch:
        images.append(image)
        max_boxes = max(max_boxes, target["bbox"].shape[0])

    for image, target in batch:
        num_boxes = target["bbox"].shape[0]

        bbox = torch.zeros((max_boxes, 4), dtype=torch.float32)
        cls = torch.zeros((max_boxes,), dtype=torch.int64)

        if num_boxes > 0:
            bbox[:num_boxes] = target["bbox"]
            cls[:num_boxes] = target["cls"]

        targets["bbox"].append(bbox)
        targets["cls"].append(cls)
        targets["img_size"].append(target["img_size"])
        targets["img_scale"].append(target["img_scale"])
        targets["label_num_positives"].append(
            torch.tensor(num_boxes, dtype=torch.float32)
        )

    images = torch.stack(images)

    targets = {
        key: torch.stack(value)
        for key, value in targets.items()
    }

    return images, targets


def move_targets_to_device(targets, device):
    return {
        key: value.to(device)
        for key, value in targets.items()
    }


def create_efficientdet_model(num_classes):
    model = create_model(
        "tf_efficientdet_d0",
        bench_task="train",
        num_classes=num_classes,
        pretrained=True,
        image_size=(IMG_SIZE, IMG_SIZE),
        bench_labeler=True,
    )

    return model


def train_one_epoch(model, data_loader, optimizer, device, epoch):
    model.train()

    total_loss = 0.0

    progress_bar = tqdm(data_loader, desc=f"Epoch {epoch}/{EPOCHS}")

    for images, targets in progress_bar:
        images = images.to(device)
        targets = move_targets_to_device(targets, device)

        output = model(images, targets)

        loss = output["loss"]

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        progress_bar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(data_loader)


def validate_one_epoch(model, data_loader, device):
    model.eval()

    total_loss = 0.0

    with torch.no_grad():
        for images, targets in tqdm(data_loader, desc="Validation"):
            images = images.to(device)
            targets = move_targets_to_device(targets, device)

            output = model(images, targets)

            loss = output["loss"]
            total_loss += loss.item()

    return total_loss / len(data_loader)


def save_loss_plot(results_csv, output_path):
    df = pd.read_csv(results_csv)

    plt.figure(figsize=(9, 5))
    plt.plot(df["epoch"], df["train/loss"], marker="o", label="train/loss")
    plt.plot(df["epoch"], df["val/loss"], marker="o", label="val/loss")
    plt.title("EfficientDet-D0: функция потерь")
    plt.xlabel("Эпоха")
    plt.ylabel("Loss")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path / "loss_curve.png", dpi=200)
    plt.close()


def train_efficientdet():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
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

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    model = create_efficientdet_model(num_classes)
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    rows = []
    best_val_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            epoch,
        )

        val_loss = validate_one_epoch(
            model,
            val_loader,
            device,
        )

        row = {
            "epoch": epoch,
            "train/loss": train_loss,
            "val/loss": val_loss,
            "lr": optimizer.param_groups[0]["lr"],
        }

        rows.append(row)

        results_df = pd.DataFrame(rows)
        results_df.to_csv(RESULTS_DIR / "results.csv", index=False)

        print(
            f"Epoch {epoch}: "
            f"train_loss={train_loss:.4f}, "
            f"val_loss={val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), RESULTS_DIR / "best.pt")

        torch.save(model.state_dict(), RESULTS_DIR / "last.pt")

        save_loss_plot(RESULTS_DIR / "results.csv", RESULTS_DIR)

    print("Training finished.")
    print("Best validation loss:", best_val_loss)
    print("Results saved to:", RESULTS_DIR)


if __name__ == "__main__":
    train_efficientdet()