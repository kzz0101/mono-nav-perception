import argparse
from pathlib import Path
from typing import List

import cv2
import numpy as np

from src.detector import ObjectDetector
from src.distance import DistanceEstimator, load_camera_config
from src.visualize import draw_detections, render_bev_panel


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def process_frame(
    frame: np.ndarray,
    detector: ObjectDetector,
    estimator: DistanceEstimator,
    display_names: dict,
    show_bev: bool = False,
) -> np.ndarray:
    detections = detector.predict(frame)
    for det in detections:
        dist = estimator.estimate_pinhole(det.bbox, det.class_name, frame.shape[:2])
        det.distance_m = dist
        if dist is not None:
            det.lateral_m = estimator.estimate_lateral_offset(det.bbox, dist, frame.shape[:2])

    annotated = draw_detections(frame, detections, display_names=display_names)
    if show_bev:
        bev = render_bev_panel(detections, height=annotated.shape[0], width=320, display_names=display_names)
        annotated = np.hstack([annotated, bev])
    return annotated


def run_inference(args: argparse.Namespace) -> None:
    intrinsics, heights, display_names = load_camera_config(args.camera_config)
    detector = ObjectDetector(
        weights_path=args.weights,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        imgsz=args.imgsz,
        device=args.device,
    )
    estimator = DistanceEstimator(intrinsics=intrinsics, object_heights_m=heights)

    source = Path(args.source)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    if source.is_dir():
        images: List[Path] = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        for img_path in images:
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            out = process_frame(frame, detector, estimator, display_names, show_bev=args.bev)
            cv2.imwrite(str(out_dir / img_path.name), out)
        print(f"Saved {len(images)} annotated images to {out_dir}")
        return

    if source.suffix.lower() in IMAGE_EXTS:
        frame = cv2.imread(str(source))
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {source}")
        out = process_frame(frame, detector, estimator, display_names, show_bev=args.bev)
        out_path = out_dir / source.name
        cv2.imwrite(str(out_path), out)
        print(f"Saved annotated image to {out_path}")
        return

    if source.suffix.lower() in VIDEO_EXTS:
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {source}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_w = w + 320 if args.bev else w
        out_path = out_dir / f"{source.stem}_annotated.mp4"
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, h))

        frame_count = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            out = process_frame(frame, detector, estimator, display_names, show_bev=args.bev)
            writer.write(out)
            frame_count += 1

        cap.release()
        writer.release()
        print(f"Saved {frame_count} annotated frames to {out_path}")
        return

    raise ValueError(f"Unsupported source: {source}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run object detection + geometric distance estimation.")
    parser.add_argument("--weights", type=str, required=True, help="Path to .pt or .onnx weights.")
    parser.add_argument("--source", type=str, required=True, help="Image file, folder, or video file.")
    parser.add_argument("--output", type=str, default="results", help="Directory to save annotated outputs.")
    parser.add_argument("--camera-config", type=str, default="configs/camera.yaml", help="Camera & height config.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--device", type=str, default="cpu", help="'cpu' or CUDA device index (e.g. '0').")
    parser.add_argument("--bev", action="store_true", help="Append a 2D Bird's-Eye View radar panel.")
    return parser.parse_args()


if __name__ == "__main__":
    run_inference(parse_args())
