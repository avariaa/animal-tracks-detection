# Animal Tracks Detection

Проект по детектированию и классификации следов животных с использованием современных моделей компьютерного зрения.

## Используемые модели

- YOLOv8n
- YOLO11n
- RT-DETR-L
- Faster R-CNN
- EfficientDet-D0

## Структура проекта

```
configs/
data/
notebooks/
results/
src/
main.py
```

## Датасет

Используется датасет Animal Footprints Dataset, подготовленный в форматах YOLO и COCO.

- YOLO — для YOLOv8, YOLO11 и RT-DETR.
- COCO — для Faster R-CNN и EfficientDet.

## Основные библиотеки

- Python 3.12
- PyTorch
- Ultralytics
- torchvision
- effdet
- pandas
- matplotlib

## Запуск

Для запуска обучения используются отдельные скрипты из папки

```
src/models/
```

Например

```bash
python src/models/yolov8.py
```

или

```bash
python src/models/rtdetr.py
```

## Результаты

Результаты обучения сохраняются в

```
results/logs/
```

Графики для отчета располагаются в

```
results/plots/
```