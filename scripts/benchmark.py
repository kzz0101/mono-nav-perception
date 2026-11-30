import argparse
import platform
import sys
import time
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.detector import ObjectDetector


def load_sample_frames(image_dir: Optional[Path], count: int, imgsz: int) -> List[np.ndarray]:
    frames: List[np.ndarray] = []
    if image_dir and image_dir.exists():
        for p in sorted(image_dir.iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                img = cv2.imread(str(p))
                if img is not None:
                    frames.append(img)
                if len(frames) >= count:
                    break
    if not frames:
        rng = np.random.default_rng(42)
        frames = [rng.integers(0, 255, size=(imgsz, imgsz, 3), dtype=np.uint8) for _ in range(min(count, 10))]
    return frames


def benchmark_model(
    weights_path: Path,
    frames: List[np.ndarray],
    device: str,
    imgsz: int,
    warmup: int,
    iters: int,
) -> dict:
    detector = ObjectDetector(weights_path=weights_path, imgsz=imgsz, device=device)

    for i in range(warmup):
        detector.predict(frames[i % len(frames)])

    t0 = time.perf_counter()
    for i in range(iters):
        detector.predict(frames[i % len(frames)])
    elapsed = time.perf_counter() - t0

    avg_ms = (elapsed / iters) * 1000.0
    fps = iters / elapsed
    size_mb = weights_path.stat().st_size / (1024 * 1024)

    return {
        "model": weights_path.name,
        "backend": detector.backend,
        "device": device,
        "size_mb": size_mb,
        "latency_ms": avg_ms,
        "fps": fps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark PyTorch and ONNX models (FPS, latency, size).")
    parser.add_argument("--models", nargs="+", required=True, help="List of .pt or .onnx weight paths.")
    parser.add_argument("--image-dir", type=str, default=None, help="Optional folder of test images.")
    parser.add_argument("--device", type=str, default="cpu", help="'cpu' or CUDA device index (e.g. '0').")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference input size.")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations.")
    parser.add_argument("--iters", type=int, default=50, help="Timed iterations.")
    args = parser.parse_args()

    frames = load_sample_frames(Path(args.image_dir) if args.image_dir else None, count=args.iters, imgsz=args.imgsz)

    print(f"Hardware: {platform.processor() or platform.machine()} | Device: {args.device} | Iters: {args.iters}")
    print()
    print("| Model | Backend | Size (MB) | Latency (ms) | FPS |")
    print("| --- | --- | ---: | ---: | ---: |")

    for m in args.models:
        row = benchmark_model(Path(m), frames, args.device, args.imgsz, args.warmup, args.iters)
        print(
            f"| `{row['model']}` | {row['backend']} | {row['size_mb']:.2f} | "
            f"{row['latency_ms']:.1f} | {row['fps']:.1f} |"
        )


if __name__ == "__main__":
    main()
