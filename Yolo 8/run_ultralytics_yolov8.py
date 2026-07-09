import os
from pathlib import Path
import cv2
import torch
import numpy as np
from ultralytics import YOLO
import sys

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
VIDEO_DIR = PROJECT_DIR / "pruebas" / "video"
WEIGHTS = BASE_DIR / "exp.pt"
OUT_DIR = PROJECT_DIR / "predictions"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Paleta de colores para las clases (en formato BGR para OpenCV)
CLASS_COLORS = {
    'green': (0, 200, 0),                       # Verde
    'pedestrian Traffic Light': (0, 165, 255),  # Naranja (BGR)
    'red': (60, 20, 220),                       # Rojo (BGR)
    'signal-light': (180, 130, 70)              # Azul acero (BGR)
}

DEFAULT_COLOR = (0, 255, 0)                     # Verde por defecto

print("PyTorch:", torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))

print("Loading YOLOv8 model from", WEIGHTS)
model = YOLO(str(WEIGHTS))
model.conf = 0.25
model.iou = 0.45

# Obtener videos en pruebas/video
video_exts = ("*.mp4", "*.avi", "*.mov", "*.mkv")
video_files = []
for ext in video_exts:
    video_files.extend(sorted(VIDEO_DIR.glob(ext)))
video_files = sorted(video_files)

print(f"Found {len(video_files)} videos in {VIDEO_DIR}")

for video_path in video_files:
    print(f"\nProcessing video: {video_path.name}")
    
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"ERROR: Could not open video {video_path}")
        continue
        
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if fps <= 0:
        fps = 30.0
        
    out_path = OUT_DIR / f"processed_{video_path.name}"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    
    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        
        # Inferencia con YOLOv8
        results = model(frame, verbose=False)
        r = results[0]
        
        if hasattr(r, "boxes") and r.boxes is not None and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.cpu().numpy()
            conf = r.boxes.conf.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(int)
            
            for (x1, y1, x2, y2), c, cl in zip(xyxy, conf, cls):
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                cls_name = model.names[int(cl)]
                label = f"{cls_name}: {c:.2f}"
                
                # Obtener color para la clase, por defecto verde
                color = CLASS_COLORS.get(cls_name, DEFAULT_COLOR)
                
                # Dibujar bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Dibujar etiqueta
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 5, y1), color, -1)
                cv2.putText(frame, label, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                
        out.write(frame)
        
        # Mostrar progreso
        if frame_count % 50 == 0 or frame_count == total_frames:
            percentage = (frame_count / total_frames) * 100 if total_frames > 0 else 0
            print(f"Progress: Frame {frame_count}/{total_frames} ({percentage:.1f}%)", end='\r')
            sys.stdout.flush()
            
    print(f"\nVideo processed successfully. Saved to: {out_path}")
    cap.release()
    out.release()

print('\nDone processing all videos.')
