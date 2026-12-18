"""
Core detection engine — dual-model YOLOv8 system.
  Model 1: COCO-pretrained YOLOv8n → persons + vehicles/machines
  Model 2: PPE model (best.pt)     → hardhat / no-hardhat detection
"""

from ultralytics import YOLO
import numpy as np


PERSON_CLASS = 0

MACHINE_NAMES = {"car", "motorcycle", "bus", "truck", "boat", "bicycle"}


class SafetyDetector:
    """Dual-model detector: COCO for persons/machines, PPE for hardhats."""

    def __init__(self, weights="yolov8n.pt", ppe_weights=None,
                 conf=0.25, iou=0.45, imgsz=1280):
        # Primary model — COCO pretrained (persons + vehicles)
        self.model = YOLO(weights)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.class_names = self.model.names

        # Secondary model — PPE detection (hardhat)
        self.ppe_model = None
        self.ppe_class_names = {}
        if ppe_weights:
            try:
                self.ppe_model = YOLO(ppe_weights)
                self.ppe_class_names = self.ppe_model.names
                print(f"[INFO] PPE model loaded: {ppe_weights}")
                print(f"[INFO] PPE classes: {list(self.ppe_class_names.values())}")
            except Exception as e:
                print(f"[WARN] Could not load PPE model: {e}")

    def detect(self, frame):
        """Run COCO model. Returns list of Detection objects."""
        results = self.model.predict(
            frame, conf=self.conf, iou=self.iou,
            imgsz=self.imgsz, verbose=False,
        )
        detections = []
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            for i in range(len(boxes)):
                det = Detection(
                    bbox=boxes.xyxy[i].cpu().numpy().astype(int),
                    confidence=float(boxes.conf[i]),
                    class_id=int(boxes.cls[i]),
                    class_name=self.class_names[int(boxes.cls[i])],
                )
                detections.append(det)
        return detections

    def detect_ppe(self, frame):
        """Run PPE model. Returns list of Detection objects."""
        if self.ppe_model is None:
            return []
        results = self.ppe_model.predict(
            frame, conf=0.45, iou=self.iou,
            imgsz=self.imgsz, verbose=False,
        )
        detections = []
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            for i in range(len(boxes)):
                det = Detection(
                    bbox=boxes.xyxy[i].cpu().numpy().astype(int),
                    confidence=float(boxes.conf[i]),
                    class_id=int(boxes.cls[i]),
                    class_name=self.ppe_class_names[int(boxes.cls[i])],
                )
                detections.append(det)
        return detections

    def get_persons(self, detections):
        """Filter COCO detections to persons."""
        return [d for d in detections if d.class_id == PERSON_CLASS]

    def get_machines(self, detections):
        """Filter COCO detections to vehicles/machinery."""
        return [d for d in detections if d.class_name.lower() in MACHINE_NAMES]

    def get_ppe_violations(self, ppe_detections, persons=None):
        """Get PPE violations that overlap with a detected person."""
        violations = []
        for d in ppe_detections:
            name_lower = d.class_name.lower()
            if "no-" in name_lower or "no " in name_lower:
                # Only count if it overlaps with a person (if persons provided)
                if persons:
                    if self._overlaps_any(d, persons):
                        violations.append(d)
                else:
                    violations.append(d)
        return violations

    def get_ppe_ok(self, ppe_detections, persons=None):
        """Get correct PPE detections that overlap with a person."""
        ok_keywords = {"hardhat", "helmet", "safety vest", "vest", "hard-hat"}
        ok = []
        for d in ppe_detections:
            if d.class_name.lower() in ok_keywords:
                if persons:
                    if self._overlaps_any(d, persons):
                        ok.append(d)
                else:
                    ok.append(d)
        return ok

    def _overlaps_any(self, det, persons):
        """Check if detection bbox overlaps with any person bbox."""
        dx1, dy1, dx2, dy2 = det.bbox
        for p in persons:
            px1, py1, px2, py2 = p.bbox
            # Check if PPE detection is inside or near the person's upper body
            overlap_x = max(0, min(dx2, px2) - max(dx1, px1))
            overlap_y = max(0, min(dy2, py2) - max(dy1, py1))
            if overlap_x > 0 and overlap_y > 0:
                return True
        return False


class Detection:
    """Single detection result."""

    def __init__(self, bbox, confidence, class_id, class_name):
        self.bbox = bbox          # [x1, y1, x2, y2]
        self.confidence = confidence
        self.class_id = class_id
        self.class_name = class_name

    @property
    def center(self):
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def bottom_center(self):
        """Foot position — better for zone intrusion checks."""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, y2)

    def __repr__(self):
        return f"Detection({self.class_name}, conf={self.confidence:.2f})"
