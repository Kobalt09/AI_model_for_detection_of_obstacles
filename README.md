# Edge YOLOv8n inference branch

Esta rama está pensada para ejecutar inferencia con YOLOv8n en un dispositivo de edge computing con los elementos mínimos necesarios:

- pesos del modelo: [Yolo 8/exp.pt](Yolo%208/exp.pt)
- script de inferencia: [Yolo 8/model_yolov8.py](Yolo%208/model_yolov8.py)
- dataset: [pedestrian Traffic Light.v1i.yolov5pytorch](pedestrian%20Traffic%20Light.v1i.yolov5pytorch)

## Requisitos

```bash
pip install -r requirements-edge.txt
```

## Ejecución

```bash
python "Yolo 8/model_yolov8.py" --source "pedestrian Traffic Light.v1i.yolov5pytorch/test/images" --output predictions
```

Puedes apuntar `--source` a una carpeta con imágenes o a un archivo individual.
