import argparse
from pathlib import Path
import shutil
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a pretrained YOLO model via transfer learning.")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Pretrained backbone (e.g. yolov8n.pt, yolov8s.pt).")
    parser.add_argument("--data", type=str, default="data/cone_distance/data.yaml", help="Path to data.yaml.")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--device", type=str, default="0", help="CUDA device ('0') or 'cpu'.")
    parser.add_argument("--name", type=str, default=None, help="Run name under runs/detect/.")
    parser.add_argument("--save-best-to", type=str, default=None, help="Optional path to copy best.pt.")
    args = parser.parse_args()

    run_name = args.name or Path(args.model).stem
    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project="runs/detect",
        name=run_name,
        exist_ok=True,
        patience=10,
        workers=4,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if args.save_best_to and best_pt.exists():
        dest = Path(args.save_best_to)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, dest)
        print(f"Copied best weights to {dest}")


if __name__ == "__main__":
    main()
