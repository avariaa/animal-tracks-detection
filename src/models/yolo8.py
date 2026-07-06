from pathlib import Path
from ultralytics import YOLO


def train_yolov8(
    data_yaml: str | Path = "data/animal-footprints-yolo/data.yaml",
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    device: int = 0,
    seed: int = 42,
    project: str | Path = "C:/Users/1/Desktop/vs/animal-tracks-detection/results/logs",
    name: str = "yolov8n_baseline",
):
    model = YOLO("yolov8n.pt")

    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        workers=0,
        device=device,
        project=str(project),
        name=name,
        seed=seed,
    )

    return results


if __name__ == "__main__":
    train_yolov8()