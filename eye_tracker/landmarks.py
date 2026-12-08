"""MediaPipe Face Landmarker wrapper. One detector instance, created once and reused."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Landmark indices (MediaPipe face mesh, "left"/"right" are the subject's own left/right).
RIGHT_EYE_OUTER, RIGHT_EYE_INNER = 33, 133
LEFT_EYE_INNER, LEFT_EYE_OUTER = 362, 263
RIGHT_IRIS_CENTER, LEFT_IRIS_CENTER = 468, 473
RIGHT_IRIS_RING = (469, 470, 471, 472)
LEFT_IRIS_RING = (474, 475, 476, 477)
RIGHT_EYE_CONTOUR = (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7)
LEFT_EYE_CONTOUR = (362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382)
FACE_OVAL = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
)  # fmt: skip
N_LANDMARKS = 478


@dataclass
class FaceObservation:
    landmarks: np.ndarray  # (478, 3) float32, x/y normalised to image width/height
    blendshapes: dict[str, float]  # 52 named scores in [0, 1]
    transform: np.ndarray  # (4, 4) canonical face -> camera, translation in cm (approximate)
    image_size: tuple[int, int]  # (width, height)

    def pixels(self) -> np.ndarray:
        """Landmark x, y in pixel coordinates, shape (478, 2)."""
        w, h = self.image_size
        return self.landmarks[:, :2] * np.array([w, h], dtype=np.float32)

    def bbox(self) -> tuple[float, float, float, float]:
        """Tight landmark bounding box in pixels: x0, y0, x1, y1."""
        px = self.pixels()
        x0, y0 = px.min(axis=0)
        x1, y1 = px.max(axis=0)
        return float(x0), float(y0), float(x1), float(y1)


class FaceLandmarker:
    def __init__(self, model_file: Path):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_file)),
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1,
        )
        self._detector = vision.FaceLandmarker.create_from_options(options)

    def detect(self, bgr: np.ndarray) -> FaceObservation | None:
        """Run on one BGR frame (OpenCV order). Returns None when no face is found."""
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._detector.detect(image)
        if not result.face_landmarks:
            return None
        landmarks = np.array([[p.x, p.y, p.z] for p in result.face_landmarks[0]], dtype=np.float32)
        blend = {}
        if result.face_blendshapes:
            blend = {c.category_name: float(c.score) for c in result.face_blendshapes[0]}
        transform = np.eye(4, dtype=np.float64)
        if result.facial_transformation_matrixes:
            transform = np.array(result.facial_transformation_matrixes[0], dtype=np.float64).reshape(4, 4)
        h, w = bgr.shape[:2]
        return FaceObservation(landmarks=landmarks, blendshapes=blend, transform=transform, image_size=(w, h))

    def close(self) -> None:
        try:
            self._detector.close()
        except Exception:  # mediapipe can raise during interpreter shutdown
            pass
