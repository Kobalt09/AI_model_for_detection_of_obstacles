# Instrucciones de uso del modelo YOLOv8n

Este proyecto está preparado para ejecutar inferencia con YOLOv8n en modo de pruebas y también en un dispositivo de edge computing.

## 1. Requisitos

Instala las dependencias mínimas:

```bash
pip install -r requirements-edge.txt
```

## 2. Ejecutar en modo de pruebas

### Opción A: sobre una carpeta de imágenes

```bash
python "Yolo 8/model_yolov8.py" --source "pedestrian Traffic Light.v1i.yolov5pytorch/test/images" --output predictions
```

### Opción B: sobre una imagen específica

```bash
python "Yolo 8/model_yolov8.py" --source "pedestrian Traffic Light.v1i.yolov5pytorch/test/images/tu_imagen.jpg" --output predictions
```

### Opción C: cambiar el umbral de confianza

```bash
python "Yolo 8/model_yolov8.py" --source "pedestrian Traffic Light.v1i.yolov5pytorch/test/images" --conf 0.3 --output predictions
```

## 3. Ejecutar en el dispositivo de edge

Para usar el modelo en un dispositivo con cámara o entrada en tiempo real, el flujo recomendado es:

1. Asegúrate de que el archivo de pesos exista:
   - [Yolo 8/exp.pt](Yolo%208/exp.pt)

2. Ejecuta el script desde la carpeta del proyecto:

```bash
python "Yolo 8/model_yolov8.py" --source "pedestrian Traffic Light.v1i.yolov5pytorch/test/images" --output predictions
```

3. Si luego quieres adaptar la entrada a una cámara o a una fuente de video, puedes modificar el script para que lea desde una cámara RTSP o USB.

## 4. Notas importantes

- El dataset no debe eliminarse porque el script lo usa como fuente de pruebas.
- El archivo de pesos debe mantenerse en la carpeta [Yolo 8](Yolo%208).
- Los resultados se guardan en la carpeta [predictions](predictions).

## 5. Estructura recomendada para edge

- [Yolo 8/exp.pt](Yolo%208/exp.pt): modelo entrenado o exportado.
- [Yolo 8/model_yolov8.py](Yolo%208/model_yolov8.py): inferencia.
- [pedestrian Traffic Light.v1i.yolov5pytorch](pedestrian%20Traffic%20Light.v1i.yolov5pytorch): dataset de prueba.
- [predictions](predictions): salidas generadas.
