# mono-nav-perception

**Author:** Keerthinidhi S

Monocular object detection and pinhole distance estimation for robotics navigation (`cone`, `barrier`, `barrel`, `stop_sign`), with lightweight backbone and ONNX quantization benchmarks for edge inference.

## Repo Layout

- `configs/camera.yaml` - default camera intrinsics and object height priors
- `src/detector.py` - inference wrapper for PyTorch (`.pt`) and ONNX Runtime (`.onnx`)
- `src/distance.py` - pinhole distance calculation and focal length calibration helper
- `src/visualize.py` - bounding box overlays (`Cone, 1.5m`) and 2D bird's-eye view panel
- `scripts/download_dataset.py` - downloads and unpacks the dataset from Hugging Face
- `scripts/train.py` - transfer learning script for YOLOv8s / YOLOv8n
- `scripts/optimize.py` - ONNX FP32 export and dynamic INT8 quantization
- `scripts/benchmark.py` - latency, FPS, and model size benchmark
- `scripts/eval_distance.py` - checks pinhole distance error against LiDAR ground truth
- `notebooks/colab_train_and_benchmark.ipynb` - Colab T4 GPU training and benchmark notebook
- `infer.py` - CLI for images, folders, or videos

## Dataset

Instead of raw BDD100K (which does not separate `cone` and `barrier` classes and groups stop signs under `traffic sign`), this repo uses [`Aryan006/cone-distance-v1`](https://huggingface.co/datasets/Aryan006/cone-distance-v1). It merges `cone`, `barrier`, `barrel`, and `stop_sign` from nuScenes, Argoverse 2, COCO, and BDD100K (8,446 train / 1,815 val frames, split by scene) and includes camera intrinsics plus LiDAR ground-truth depth.

## Distance Estimation

Forward distance $Z$ is estimated from the pinhole camera model:

$$Z = \frac{f_y \cdot H_{\text{real}}}{h_{\text{bbox}}}$$

where $f_y$ is vertical focal length in pixels (scaled to frame resolution), $H_{\text{real}}$ is the class height prior from `configs/camera.yaml`, and $h_{\text{bbox}}$ is the detected box height in pixels. Lateral offset $X = \frac{(u_{\text{center}} - c_x) \cdot Z}{f_x}$ is used to plot detections onto the optional `--bev` panel.

Accuracy drops when objects are occluded, cut off at the frame border, or differ from the assumed class height.

## Setup and Usage

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Training and GPU benchmarking were run on a Colab T4 using `notebooks/colab_train_and_benchmark.ipynb`. Local CPU inference and benchmarking:

```bash
# Run on an image, folder, or video
python infer.py --weights weights/yolov8n_fp32.onnx --source path/to/images --output results --bev

# Export and quantize a trained .pt model
python scripts/optimize.py --weights weights/yolov8n_best.pt --out-dir weights

# Benchmark CPU FPS
python scripts/benchmark.py \
  --models weights/yolov8s_best.pt weights/yolov8n_best.pt weights/yolov8n_fp32.onnx weights/yolov8n_int8.onnx \
  --device cpu --iters 30

# Evaluate distance accuracy on the val set
python scripts/download_dataset.py --val-only
python scripts/eval_distance.py --dataset-dir data/cone_distance
```

## Results

### Validation Accuracy (25 epochs, 640x640, 1,815 val images)

| Model | Params | GFLOPs | `cone` mAP@50 | `barrier` mAP@50 | `stop_sign` mAP@50 | 3-Class Mean | All-4 mAP@50 | All-4 mAP@50-95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `yolov8s_best.pt` | 11.1M | 28.4 | 0.595 | 0.606 | 0.759 | 0.653 | 0.521 | 0.304 |
| `yolov8n_best.pt` | 3.1M | 8.6 | 0.453 | 0.618 | 0.725 | 0.599 | 0.456 | 0.282 |

Overall 4-class mAP@50 is lowered by `barrel` (only 24 val frames, mostly far away at ~63 m median depth). On the three target classes (`cone`, `barrier`, `stop_sign`), `YOLOv8n` stays close to `YOLOv8s` with 3.6x fewer parameters.

### Edge Optimization (Before vs. After)

Measured at `640x640` on local AMD64 CPU (5 warmup + 30 iters) and Google Colab (Tesla T4 GPU + Intel Xeon 2.0 GHz CPU):

| Model | Variant | Size (MB) | Local CPU (ms) | Local CPU FPS | Colab CPU FPS | Colab T4 GPU FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `yolov8s_best.pt` | Baseline (PyTorch FP32) | 21.46 | 160.3 | 6.2 | 3.6 | 92.5 |
| `yolov8n_best.pt` | Lightweight backbone (PyTorch FP32) | 6.19 | 71.6 | 14.0 | 10.4 | 85.3 |
| `yolov8n_fp32.onnx` | ONNX Runtime FP32 | 12.16 | 67.5 | 14.8 | 10.2 | 130.6 |
| `yolov8n_int8.onnx` | ONNX Runtime INT8 (dynamic) | 3.31 | 95.8 | 10.4 | 6.7 | 6.3* |

Moving from `YOLOv8s` to `YOLOv8n` + ONNX FP32 gave 2.39x higher local CPU FPS (6.2 to 14.8) and 1.41x higher T4 GPU FPS (92.5 to 130.6). Dynamic INT8 quantization reduced model size to 3.31 MB (6.5x smaller than baseline), though dynamic activation quantization adds x86 CPU overhead compared to FP32 ONNX. \*On CUDA, dynamic `ConvInteger` ops fall back to CPU, causing GPU FPS to drop to 6.3.

### Distance Error vs. LiDAR Ground Truth

Evaluated across 881 validation objects within 50 m (`scripts/eval_distance.py`):

| Class | Count | MAE (m) | Median Abs Err (m) | Median Rel Err (%) |
| --- | ---: | ---: | ---: | ---: |
| `barrel` | 114 | 2.67 | 2.76 | 6.3% |
| `barrier` | 477 | 3.07 | 1.82 | 11.6% |
| `cone` | 266 | 5.57 | 4.90 | 25.8% |
| `stop_sign` | 24 | 3.22 | 3.22 | 15.5% |
| Overall | 881 | 3.78 | 2.82 | 14.7% |

### Sample Outputs

Generated locally on CPU with `weights/yolov8n_fp32.onnx --bev`:

![Cone detections with distance and BEV](results/sample_3_cone.jpg)

![Barrier detections with distance and BEV](results/sample_5_barrier.jpg)

![Stop sign detection with distance and BEV](results/sample_2_stop_sign.jpg)

## License & Dataset Attribution

- Code in this repository is for educational/research use (MIT License).
- Training and validation data come from [`Aryan006/cone-distance-v1`](https://huggingface.co/datasets/Aryan006/cone-distance-v1); underlying source datasets retain their original licenses (nuScenes and Argoverse 2: non-commercial research; COCO: CC BY 4.0; BDD100K: BSD-3-Clause). Pretrained YOLOv8 weights follow Ultralytics' AGPL-3.0 license.

## Contact

- **Name:** Keerthinidhi S
- **Phone:** +91 9176664568
- **Email:** keerthinidhi.05@gmail.com
