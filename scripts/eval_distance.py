import argparse
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.distance import CameraIntrinsics, DistanceEstimator, load_camera_config


def load_sensor_calibs(calib_dir: Path) -> Dict[str, CameraIntrinsics]:
    calibs: Dict[str, CameraIntrinsics] = {}
    if not calib_dir.exists():
        return calibs
    for p in calib_dir.glob("*.yaml"):
        with open(p, "r", encoding="utf-8") as f:
            c = yaml.safe_load(f)
        K = c["K"]
        calibs[p.stem] = CameraIntrinsics(
            fx=float(K[0][0]),
            fy=float(K[1][1]),
            cx=float(K[0][2]),
            cy=float(K[1][2]),
            cam_height_m=float(c.get("cam_height_m", 1.5)),
        )
    return calibs


def evaluate_distance(dataset_dir: Path, camera_config: Path, max_gt_dist: float = 50.0) -> None:
    manifest_path = dataset_dir / "manifest.parquet"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.parquet not found in {dataset_dir}")

    default_cam, heights, _ = load_camera_config(camera_config)
    calibs = load_sensor_calibs(dataset_dir / "calib")

    df = pd.read_parquet(manifest_path)
    if "class" in df.columns and "class_name" not in df.columns:
        df = df.rename(columns={"class": "class_name"})
    if "split" in df.columns:
        df = df[df["split"] == "val"]
    df = df[df["gt_distance_m"].notna() & (df["gt_distance_m"] > 0) & (df["gt_distance_m"] <= max_gt_dist)]

    records = []
    for row in df.itertuples(index=False):
        cls_name = str(getattr(row, "class_name", getattr(row, "class", ""))).lower()
        if cls_name not in heights:
            continue

        # Support either (x1, y1, x2, y2) or (bbox_h_px / y_min, y_max)
        if hasattr(row, "y2") and hasattr(row, "y1"):
            box_h = float(row.y2) - float(row.y1)
            bbox = (float(row.x1), float(row.y1), float(row.x2), float(row.y2))
        elif hasattr(row, "bbox_xyxy"):
            x1, y1, x2, y2 = row.bbox_xyxy
            box_h = float(y2) - float(y1)
            bbox = (float(x1), float(y1), float(x2), float(y2))
        else:
            continue

        if box_h < 8.0:
            continue

        sensor_id = getattr(row, "sensor_id", None)
        cam = calibs.get(str(sensor_id), default_cam) if sensor_id else default_cam
        est = DistanceEstimator(cam, heights)
        pred_z = est.estimate_pinhole(bbox, cls_name)
        if pred_z is None:
            continue

        gt_z = float(row.gt_distance_m)
        abs_err = abs(pred_z - gt_z)
        rel_err = abs_err / gt_z
        records.append((cls_name, gt_z, pred_z, abs_err, rel_err))

    res = pd.DataFrame(records, columns=["class", "gt_m", "pred_m", "abs_err_m", "rel_err"])
    print(f"Evaluated {len(res)} val objects with LiDAR ground truth (<= {max_gt_dist:.0f}m):")
    print()
    print("| Class | Count | MAE (m) | Median Abs Err (m) | Median Rel Err (%) |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for cls_name, grp in res.groupby("class"):
        print(
            f"| {cls_name} | {len(grp)} | {grp['abs_err_m'].mean():.2f} | "
            f"{grp['abs_err_m'].median():.2f} | {grp['rel_err'].median() * 100:.1f}% |"
        )
    print(
        f"| **Overall** | **{len(res)}** | **{res['abs_err_m'].mean():.2f}** | "
        f"**{res['abs_err_m'].median():.2f}** | **{res['rel_err'].median() * 100:.1f}%** |"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate pinhole distance accuracy against LiDAR GT.")
    parser.add_argument("--dataset-dir", type=str, default="data/cone_distance")
    parser.add_argument("--camera-config", type=str, default="configs/camera.yaml")
    parser.add_argument("--max-dist", type=float, default=50.0, help="Max GT range in meters.")
    args = parser.parse_args()
    evaluate_distance(Path(args.dataset_dir), Path(args.camera_config), max_gt_dist=args.max_dist)


if __name__ == "__main__":
    main()
