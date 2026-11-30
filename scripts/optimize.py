import argparse
from pathlib import Path
import shutil

from onnxruntime.quantization import QuantType, quantize_dynamic
from ultralytics import YOLO


def export_and_quantize(weights_path: Path, out_dir: Path, imgsz: int = 640) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = weights_path.stem

    print(f"Exporting {weights_path} to ONNX (FP32, imgsz={imgsz})...")
    model = YOLO(str(weights_path))
    exported = Path(model.export(format="onnx", imgsz=imgsz, opset=12, simplify=False, dynamic=False))

    onnx_fp32 = out_dir / f"{stem}_fp32.onnx"
    shutil.move(str(exported), str(onnx_fp32))

    onnx_int8 = out_dir / f"{stem}_int8.onnx"
    print(f"Applying ONNX Runtime INT8 dynamic quantization -> {onnx_int8}...")
    quantize_dynamic(
        model_input=str(onnx_fp32),
        model_output=str(onnx_int8),
        weight_type=QuantType.QUInt8,
        per_channel=False,
    )

    pt_mb = weights_path.stat().st_size / (1024 * 1024)
    fp32_mb = onnx_fp32.stat().st_size / (1024 * 1024)
    int8_mb = onnx_int8.stat().st_size / (1024 * 1024)
    print(f"Sizes -> PyTorch FP32: {pt_mb:.2f} MB | ONNX FP32: {fp32_mb:.2f} MB | ONNX INT8: {int8_mb:.2f} MB")
    return onnx_fp32, onnx_int8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export YOLO .pt model to ONNX FP32 and INT8.")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained .pt weights.")
    parser.add_argument("--out-dir", type=str, default="weights", help="Output directory for ONNX models.")
    parser.add_argument("--imgsz", type=int, default=640, help="Export input resolution.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    export_and_quantize(Path(args.weights), Path(args.out_dir), imgsz=args.imgsz)
