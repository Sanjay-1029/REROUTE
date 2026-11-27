"""Local visual perception engine with lazy optional YOLO loading and OpenCV fallback."""

from __future__ import annotations

from datetime import datetime
import importlib.util
from typing import Any


class VisionEngine:
    """Provides local candidate obstacle perception without forcing heavy GPU imports at startup."""

    def __init__(self, model_path: str = "yolo11n.pt", confidence_threshold: float = 0.25, lazy: bool = True):
        self.camera = None
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.model: Any = None
        self._yolo_available: bool | None = None

        if not lazy:
            self._ensure_yolo_model()

    @staticmethod
    def _cv2():
        import cv2

        return cv2

    def _ensure_yolo_model(self) -> bool:
        if self._yolo_available is not None:
            return self._yolo_available
        if importlib.util.find_spec("ultralytics") is None:
            self._yolo_available = False
            return False
        try:
            from ultralytics import YOLO

            self.model = YOLO(self.model_path)
            self._yolo_available = True
            return True
        except Exception:
            self._yolo_available = False
            return False

    def load_image(self, image_path: str):
        cv2 = self._cv2()
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Could not load image: {image_path}")
        return image

    def process_image(self, image):
        if image is None:
            raise ValueError("Invalid image input.")
        cv2 = self._cv2()
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def detect_obstacles(self, image):
        cv2 = self._cv2()
        gray = self.process_image(image)
        return cv2.Canny(gray, 50, 150)

    def detect_obstacle_regions(self, image) -> list[dict[str, Any]]:
        cv2 = self._cv2()
        edges = self.detect_obstacles(image)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        regions = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 500:
                x, y, w, h = cv2.boundingRect(contour)
                regions.append({
                    "x": int(x),
                    "y": int(y),
                    "width": int(w),
                    "height": int(h),
                    "area": float(area),
                })
        return regions

    def detect_objects(self, image) -> list[dict[str, Any]]:
        if image is None:
            raise ValueError("Invalid image input.")

        image_height, image_width = image.shape[:2]

        if self._ensure_yolo_model() and self.model is not None:
            results = self.model(image, conf=self.confidence_threshold, verbose=False)
            detections = []
            for result in results:
                for box in result.boxes:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    position = self.classify_position(x1, x2, image_width)
                    detections.append({
                        "object": self.model.names[class_id],
                        "class_id": class_id,
                        "confidence": round(confidence, 3),
                        "position": position,
                        "bounding_box": [x1, y1, x2, y2],
                        "image_width": image_width,
                        "image_height": image_height,
                    })
            return detections

        # Lightweight OpenCV contour fallback when ultralytics is not installed
        regions = self.detect_obstacle_regions(image)
        fallback_detections = []
        total_area = max(1.0, float(image_width * image_height))
        for reg in regions[:10]:
            x1 = reg["x"]
            y1 = reg["y"]
            x2 = x1 + reg["width"]
            y2 = y1 + reg["height"]
            rel_conf = min(0.85, max(0.30, 0.35 + (reg["area"] / total_area) * 2.0))
            fallback_detections.append({
                "object": "contour_obstacle_candidate",
                "class_id": -1,
                "confidence": round(rel_conf, 3),
                "position": self.classify_position(x1, x2, image_width),
                "bounding_box": [x1, y1, x2, y2],
                "image_width": image_width,
                "image_height": image_height,
            })
        return fallback_detections

    @staticmethod
    def classify_position(x1: int, x2: int, image_width: int) -> str:
        object_center = (x1 + x2) / 2
        frame_center = image_width / 2
        if object_center < frame_center * 0.67:
            return "LEFT"
        if object_center > frame_center * 1.33:
            return "RIGHT"
        return "CENTER"

    @staticmethod
    def assess_obstacle_risk(detection: dict[str, Any]) -> dict[str, Any]:
        confidence = detection["confidence"]
        position = detection["position"]
        object_name = detection["object"]

        if confidence < 0.40:
            risk = "UNCERTAIN"
            uncertainty = "HIGH"
        elif position == "CENTER":
            risk = "POTENTIAL_HAZARD"
            uncertainty = "MEDIUM"
        else:
            risk = "NEEDS_INSPECTION"
            uncertainty = "MEDIUM"

        return {
            "object": object_name,
            "position": position,
            "confidence": confidence,
            "risk_level": risk,
            "uncertainty": uncertainty,
            "requires_verification": True,
        }

    def build_environment_state(self, image) -> dict[str, Any]:
        detections = self.detect_objects(image)
        observations = []
        for detection in detections:
            risk_assessment = self.assess_obstacle_risk(detection)
            observations.append({
                "object": detection["object"],
                "class_id": detection["class_id"],
                "confidence": detection["confidence"],
                "position": detection["position"],
                "bounding_box": detection["bounding_box"],
                "risk_level": risk_assessment["risk_level"],
                "uncertainty": risk_assessment["uncertainty"],
                "obstacle_candidate": True,
                "requires_verification": True,
            })

        uncertain_count = sum(1 for item in observations if item["uncertainty"] == "HIGH")
        return {
            "objects_detected": len(observations),
            "observations": observations,
            "uncertain_detections": uncertain_count,
            "perception_status": "OBJECTS_DETECTED" if observations else "NO_OBJECTS_DETECTED",
            "timestamp": datetime.now().isoformat(),
        }

    def prepare_reasoning_context(self, navigation_context: dict[str, Any], image) -> dict[str, Any]:
        if not isinstance(navigation_context, dict):
            raise TypeError("Navigation context must be a dictionary.")

        context = navigation_context.copy()
        visual_state = self.build_environment_state(image)
        context["visual_observations"] = visual_state["observations"]
        context["visual_detection_count"] = visual_state["objects_detected"]
        context["uncertain_detections"] = visual_state["uncertain_detections"]
        context["perception_source"] = "YOLO" if self._yolo_available else "OPENCV_CONTOUR_CANDIDATES"
        context["perception_status"] = visual_state["perception_status"]
        context["perception_timestamp"] = visual_state["timestamp"]
        context["visual_navigation_warning"] = any(
            item["risk_level"] == "POTENTIAL_HAZARD" for item in visual_state["observations"]
        )
        context["perception_limitation"] = (
            "Image-relative positions do not represent physical distance or grid coordinates. "
            "Visual detections are candidates, not confirmed navigation obstacles."
        )
        return context


if __name__ == "__main__":
    engine = VisionEngine()
    img = engine.load_image("test_image.jpg")
    print(engine.build_environment_state(img))
