from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


DEFAULT_CLASS_NAMES: Dict[int, str] = {
    0: "cone",
    1: "barrier",
    2: "barrel",
    3: "stop_sign",
}


@dataclass
class Detection:
    bbox: Tuple[float, float, float, float]
    class_id: int
    class_name: str
    confidence: float
    distance_m: Optional[float] = None
    lateral_m: Optional[float] = None


def _letterbox(
    image: np.ndarray,
    new_shape: int = 640,
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    h, w = image.shape[:2]
    scale = min(new_shape / h, new_shape / w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    pad_w = (new_shape - new_w) / 2.0
    pad_h = (new_shape - new_h) / 2.0

    if (w, h) != (new_w, new_h):
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    padded = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, scale, (pad_w, pad_h)


def _xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    out = np.empty_like(boxes)
    out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
    out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
    out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
    out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
    return out


class ObjectDetector:
    def __init__(
        self,
        weights_path: str | Path,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        device: str = "cpu",
        class_names: Optional[Dict[int, str]] = None,
    ):
        self.weights_path = Path(weights_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self.device = device
        self.class_names = class_names or dict(DEFAULT_CLASS_NAMES)
        self.backend = "onnx" if self.weights_path.suffix.lower() == ".onnx" else "pytorch"

        if self.backend == "onnx":
            import onnxruntime as ort

            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if device != "cpu"
                else ["CPUExecutionProvider"]
            )
            self.session = ort.InferenceSession(str(self.weights_path), providers=providers)
            self.input_name = self.session.get_inputs()[0].name
            self.model = None
        else:
            from ultralytics import YOLO

            self.model = YOLO(str(self.weights_path))
            if hasattr(self.model, "names") and self.model.names:
                self.class_names = {int(k): str(v) for k, v in self.model.names.items()}
            self.session = None

    def predict(self, image_bgr: np.ndarray) -> List[Detection]:
        if self.backend == "onnx":
            return self._predict_onnx(image_bgr)
        return self._predict_pytorch(image_bgr)

    def _predict_pytorch(self, image_bgr: np.ndarray) -> List[Detection]:
        results = self.model.predict(
            source=image_bgr,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )[0]

        detections: List[Detection] = []
        if results.boxes is None or len(results.boxes) == 0:
            return detections

        boxes = results.boxes.xyxy.cpu().numpy()
        scores = results.boxes.conf.cpu().numpy()
        cls_ids = results.boxes.cls.cpu().numpy().astype(int)

        for box, score, cid in zip(boxes, scores, cls_ids):
            name = self.class_names.get(int(cid), str(cid))
            detections.append(
                Detection(
                    bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    class_id=int(cid),
                    class_name=name,
                    confidence=float(score),
                )
            )
        return detections

    def _predict_onnx(self, image_bgr: np.ndarray) -> List[Detection]:
        orig_h, orig_w = image_bgr.shape[:2]
        padded, scale, (pad_w, pad_h) = _letterbox(image_bgr, self.imgsz)
        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]

        outputs = self.session.run(None, {self.input_name: blob})[0]
        # YOLOv8 ONNX output: (1, 4 + num_classes, num_anchors)
        preds = np.squeeze(outputs, axis=0).T

        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]
        cls_ids = np.argmax(class_scores, axis=1)
        scores = class_scores[np.arange(len(preds)), cls_ids]

        mask = scores >= self.conf_threshold
        if not np.any(mask):
            return []

        boxes_xyxy = _xywh_to_xyxy(boxes_xywh[mask])
        scores = scores[mask]
        cls_ids = cls_ids[mask]

        nms_boxes = np.column_stack(
            [
                boxes_xyxy[:, 0],
                boxes_xyxy[:, 1],
                boxes_xyxy[:, 2] - boxes_xyxy[:, 0],
                boxes_xyxy[:, 3] - boxes_xyxy[:, 1],
            ]
        ).tolist()
        indices = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(), self.conf_threshold, self.iou_threshold)
        if len(indices) == 0:
            return []

        detections: List[Detection] = []
        for idx in np.array(indices).flatten():
            x1, y1, x2, y2 = boxes_xyxy[idx]
            x1 = float(np.clip((x1 - pad_w) / scale, 0, orig_w))
            y1 = float(np.clip((y1 - pad_h) / scale, 0, orig_h))
            x2 = float(np.clip((x2 - pad_w) / scale, 0, orig_w))
            y2 = float(np.clip((y2 - pad_h) / scale, 0, orig_h))
            cid = int(cls_ids[idx])
            detections.append(
                Detection(
                    bbox=(x1, y1, x2, y2),
                    class_id=cid,
                    class_name=self.class_names.get(cid, str(cid)),
                    confidence=float(scores[idx]),
                )
            )
        return detections
