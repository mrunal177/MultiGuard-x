"""
utils/face.py
Face detection, cropping, and preprocessing using MediaPipe (with safe fallback).
"""

import cv2
import numpy as np
import mediapipe as mp
from PIL import Image
import torchvision.transforms as T
import torch

# ---------------------------------------------------------------------------
# Safe MediaPipe initialization
# ---------------------------------------------------------------------------
USE_MP = True
_detector = None

try:
    _mp_face = mp.solutions.face_detection
except Exception:
    print("[face] MediaPipe not working → fallback mode")
    USE_MP = False


def get_face_detector():
    global _detector

    if not USE_MP:
        return None

    if _detector is None:
        _detector = _mp_face.FaceDetection(
            model_selection=1,
            min_detection_confidence=0.5
        )

    return _detector


# ---------------------------------------------------------------------------
# Image preprocessing pipeline for EfficientNet-B4
# ---------------------------------------------------------------------------
PREPROCESS = T.Compose([
    T.Resize((380, 380)),
    T.ToTensor(),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def crop_face(frame: np.ndarray, margin: float = 0.25):
    """
    Detects and crops the largest face.
    Always returns a valid image (fallback if detection fails).
    """
    h, w = frame.shape[:2]
    detector = get_face_detector()

    # 🔥 Fallback if MediaPipe unavailable
    if detector is None:
        face = frame[int(h*0.25):int(h*0.75), int(w*0.25):int(w*0.75)]
        return face, None

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = detector.process(rgb)

    # 🔥 Fallback if no face detected
    if not results.detections:
        face = frame[int(h*0.25):int(h*0.75), int(w*0.25):int(w*0.75)]
        return face, None

    best = max(results.detections, key=lambda d: d.score[0])
    bbox = best.location_data.relative_bounding_box

    x1 = max(0, int((bbox.xmin - margin * bbox.width) * w))
    y1 = max(0, int((bbox.ymin - margin * bbox.height) * h))
    x2 = min(w, int((bbox.xmin + (1 + margin) * bbox.width) * w))
    y2 = min(h, int((bbox.ymin + (1 + margin) * bbox.height) * h))

    face = frame[y1:y2, x1:x2]

    if face.size == 0:
        face = frame[int(h*0.25):int(h*0.75), int(w*0.25):int(w*0.75)]
        return face, None

    return face, (x1, y1, x2, y2)


def preprocess_face(face_bgr: np.ndarray) -> torch.Tensor:
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(face_rgb)
    tensor = PREPROCESS(pil_img).unsqueeze(0)
    return tensor.to(DEVICE)


def preprocess_full_frame(frame_bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    tensor = PREPROCESS(pil_img).unsqueeze(0)
    return tensor.to(DEVICE)