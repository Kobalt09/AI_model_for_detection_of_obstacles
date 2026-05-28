import cv2
import torch
import json

# cargar modelo (local best.pt)
model = torch.hub.load('ultralytics/yolov5', 'custom', path='best.pt', force_reload=False)
class_names = model.names

cap = cv2.VideoCapture(0)  # 0 para cámara
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # inference (acepta numpy BGR)
    results = model(frame)

    # obtener detecciones como array xyxy (píxeles)
    detections = []
    for *xyxy, conf, cls in results.xyxy[0].cpu().numpy():
        x1, y1, x2, y2 = map(int, xyxy)
        detections.append({
            "class_id": int(cls),
            "class_name": class_names[int(cls)],
            "confidence": float(conf),
            "x_min": x1, "y_min": y1, "x_max": x2, "y_max": y2
        })

    # opcional: imagen anotada (results.render() modifica frame)
    annotated = results.render()[0]  # RGB image as numpy

    # ejemplo de salida: imprimir JSON por frame (o enviar por HTTP/WebSocket)
    print(json.dumps({"frame_index": int(cap.get(cv2.CAP_PROP_POS_FRAMES)), "detections": detections}))

    # mostrar
    cv2.imshow("annotated", cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()