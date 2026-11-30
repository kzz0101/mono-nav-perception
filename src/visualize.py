from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from src.detector import Detection


CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "cone": (0, 140, 255),
    "barrier": (255, 160, 0),
    "barrel": (0, 200, 255),
    "stop_sign": (40, 40, 235),
}


def format_label(det: Detection, display_names: Optional[Dict[str, str]] = None) -> str:
    key = det.class_name.lower()
    name = (display_names or {}).get(key, det.class_name.replace("_", " ").title())
    if det.distance_m is not None:
        return f"{name}, {det.distance_m:.1f}m"
    return f"{name} ({det.confidence:.2f})"


def draw_detections(
    image_bgr: np.ndarray,
    detections: List[Detection],
    display_names: Optional[Dict[str, str]] = None,
) -> np.ndarray:
    canvas = image_bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox]
        color = CLASS_COLORS.get(det.class_name.lower(), (0, 220, 0))
        label = format_label(det, display_names)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        text_y = max(y1 - 6, th + 6)
        cv2.rectangle(canvas, (x1, text_y - th - 6), (x1 + tw + 8, text_y + baseline - 2), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 4, text_y - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return canvas


def render_bev_panel(
    detections: List[Detection],
    height: int = 480,
    width: int = 320,
    max_range_m: float = 40.0,
    half_width_m: float = 15.0,
    display_names: Optional[Dict[str, str]] = None,
) -> np.ndarray:
    bev = np.full((height, width, 3), 28, dtype=np.uint8)
    origin_x = width // 2
    origin_y = height - 24

    px_per_m_y = (height - 48) / max_range_m
    px_per_m_x = (width - 32) / (2.0 * half_width_m)

    for r in range(10, int(max_range_m) + 1, 10):
        y = int(origin_y - r * px_per_m_y)
        cv2.line(bev, (16, y), (width - 16, y), (60, 60, 60), 1)
        cv2.putText(bev, f"{r}m", (6, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1)

    cv2.line(bev, (origin_x, 16), (origin_x, origin_y), (55, 55, 55), 1)

    pts = np.array([[origin_x, origin_y - 10], [origin_x - 8, origin_y + 6], [origin_x + 8, origin_y + 6]])
    cv2.fillPoly(bev, [pts], (80, 220, 120))
    cv2.putText(bev, "BEV (Top-Down)", (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

    for det in detections:
        if det.distance_m is None or det.distance_m > max_range_m:
            continue
        lat = det.lateral_m if det.lateral_m is not None else 0.0
        px = int(np.clip(origin_x + lat * px_per_m_x, 16, width - 16))
        py = int(np.clip(origin_y - det.distance_m * px_per_m_y, 24, origin_y - 8))
        color = CLASS_COLORS.get(det.class_name.lower(), (0, 220, 0))
        cv2.circle(bev, (px, py), 6, color, -1)
        tag = format_label(det, display_names)
        cv2.putText(bev, tag, (px + 8, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (235, 235, 235), 1)

    return bev
