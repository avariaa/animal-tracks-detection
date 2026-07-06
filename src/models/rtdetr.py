from pathlib import Path
from ultralytics import RTDETR


def train_rtdetr(
    data_yaml: str | Path = "data/animal-footprints-yolo/data.yaml",
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 2,
    device: int = 0,
    seed: int = 42,
    project: str | Path = "C:/Users/1/Desktop/vs/animal-tracks-detection/results/logs",
    name: str = "rtdetr_baseline",
):
    model = RTDETR("rtdetr-l.pt")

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
    train_rtdetr()