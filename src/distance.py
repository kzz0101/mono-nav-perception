from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple
import yaml


@dataclass
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    image_width: int = 1280
    image_height: int = 720
    cam_height_m: float = 1.50

    def scaled_to(self, width: int, height: int) -> "CameraIntrinsics":
        if width == self.image_width and height == self.image_height:
            return self
        sx = width / float(self.image_width)
        sy = height / float(self.image_height)
        return CameraIntrinsics(
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
            image_width=width,
            image_height=height,
            cam_height_m=self.cam_height_m,
        )


def load_camera_config(config_path: str | Path) -> Tuple[CameraIntrinsics, Dict[str, float], Dict[str, str]]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cam_cfg = cfg["camera"]
    intrinsics = CameraIntrinsics(
        fx=float(cam_cfg["fx"]),
        fy=float(cam_cfg["fy"]),
        cx=float(cam_cfg["cx"]),
        cy=float(cam_cfg["cy"]),
        image_width=int(cam_cfg.get("image_width", 1280)),
        image_height=int(cam_cfg.get("image_height", 720)),
        cam_height_m=float(cam_cfg.get("cam_height_m", 1.50)),
    )
    heights = {k.lower(): float(v) for k, v in cfg["object_heights_m"].items()}
    display_names = {k.lower(): str(v) for k, v in cfg.get("display_names", {}).items()}
    return intrinsics, heights, display_names


def calibrate_focal_length(pixel_height: float, known_distance_m: float, real_height_m: float) -> float:
    if pixel_height <= 0 or known_distance_m <= 0 or real_height_m <= 0:
        raise ValueError("All calibration inputs must be positive.")
    return (pixel_height * known_distance_m) / real_height_m


class DistanceEstimator:
    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        object_heights_m: Dict[str, float],
        min_box_px: float = 8.0,
    ):
        self.intrinsics = intrinsics
        self.object_heights_m = {k.lower(): v for k, v in object_heights_m.items()}
        self.min_box_px = min_box_px

    def estimate_pinhole(
        self,
        bbox_xyxy: Tuple[float, float, float, float],
        class_name: str,
        frame_shape: Optional[Tuple[int, int]] = None,
    ) -> Optional[float]:
        # Z = (f_y * H_real) / h_px
        x1, y1, x2, y2 = bbox_xyxy
        box_h = y2 - y1
        if box_h < self.min_box_px:
            return None

        real_h = self.object_heights_m.get(class_name.lower())
        if real_h is None:
            return None

        cam = self.intrinsics
        if frame_shape is not None:
            h, w = frame_shape[:2]
            cam = cam.scaled_to(w, h)

        return (cam.fy * real_h) / box_h

    def estimate_lateral_offset(
        self,
        bbox_xyxy: Tuple[float, float, float, float],
        distance_m: float,
        frame_shape: Optional[Tuple[int, int]] = None,
    ) -> float:
        x1, _, x2, _ = bbox_xyxy
        u_center = 0.5 * (x1 + x2)
        cam = self.intrinsics
        if frame_shape is not None:
            h, w = frame_shape[:2]
            cam = cam.scaled_to(w, h)
        return ((u_center - cam.cx) * distance_m) / cam.fx
