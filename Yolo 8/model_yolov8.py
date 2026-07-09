import argparse
from pathlib import Path
import cv2
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = BASE_DIR / "exp.pt"
DEFAULT_SOURCE = BASE_DIR.parent / "pedestrian Traffic Light.v1i.yolov5pytorch" / "test" / "images"
DEFAULT_OUTPUT = BASE_DIR.parent / "predictions"

IMAGE_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp")


def collect_images(source: Path):
    if source.is_file():
        return [source]

    if not source.exists():
        return []

    images = []
    for ext in IMAGE_EXTS:
        images.extend(sorted(source.glob(ext)))
    return sorted(images)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inferencia mínima con YOLOv8n para edge")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="Ruta al archivo de pesos")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE), help="Carpeta o imagen de entrada")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Carpeta para guardar resultados")
    parser.add_argument("--conf", type=float, default=0.25, help="Umbral de confianza")
    parser.add_argument("--iou", type=float, default=0.45, help="Umbral IoU")
    args = parser.parse_args()

    weights_path = Path(args.weights)
    source_path = Path(args.source)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not weights_path.exists():
        raise SystemExit(f"No se encontraron pesos en {weights_path}")

    test_images = collect_images(source_path)
    if not test_images:
        raise SystemExit(f"No se encontraron imágenes en {source_path}")

    print("Cargando modelo:", weights_path)
    model = YOLO(str(weights_path))
    model.conf = args.conf
    model.iou = args.iou

    print(f"Procesando {len(test_images)} imágenes desde {source_path}")
    for img_path in test_images:
        img = cv2.imread(str(img_path))
        if img is None:
            print("ERROR: no se pudo leer", img_path)
            continue

        results = model(img, stream=False, verbose=False)
        r = results[0]

        if hasattr(r, "boxes") and r.boxes is not None and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.cpu().numpy()
            conf = r.boxes.conf.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(int)

            for (x1, y1, x2, y2), c, cl in zip(xyxy, conf, cls):
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                label = f"{model.names[int(cl)]}: {c:.2f}"
                color = (0, 255, 0)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                cv2.rectangle(img, (x1, y1 - th - 10), (x1 + tw + 5, y1), color, -1)
                cv2.putText(img, label, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        out_path = output_dir / img_path.name
        cv2.imwrite(str(out_path), img)
        print("Guardado:", out_path)

    print("Listo. Resultados guardados en:", output_dir)


if __name__ == "__main__":
    main()
