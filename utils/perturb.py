"""
utils/perturb.py
Generates 5 perturbed variants of a frame for adversarial fragility scoring.
Person 1 owns this file.
"""

import cv2
import numpy as np
import subprocess
import tempfile
import os
from typing import List


def jpeg_compress(frame: np.ndarray, quality: int = 60) -> np.ndarray:
    """Simulates JPEG compression artifact (WhatsApp / Messenger quality)."""
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, encoded = cv2.imencode(".jpg", frame, encode_param)
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def add_gaussian_noise(frame: np.ndarray, sigma: float = 10.0) -> np.ndarray:
    """Adds zero-mean Gaussian noise (simulates low-light sensor noise)."""
    noise = np.random.normal(0, sigma, frame.shape).astype(np.float32)
    noisy = frame.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def apply_blur(frame: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Gaussian blur — simulates Instagram / TikTok compression smoothing."""
    return cv2.GaussianBlur(frame, (ksize, ksize), 0)


def adjust_brightness(frame: np.ndarray, delta: int = -25) -> np.ndarray:
    """Shifts brightness — simulates exposure variation across platforms."""
    adjusted = frame.astype(np.int16) + delta
    return np.clip(adjusted, 0, 255).astype(np.uint8)


def h264_reencode(frame: np.ndarray, crf: int = 35) -> np.ndarray:
    """
    Re-encodes a single frame through H.264 compression and decodes back.
    Simulates the lossy pipeline of video sharing apps.
    Uses FFmpeg (must be installed: apt-get install ffmpeg).
    Falls back to heavy JPEG if FFmpeg is unavailable.
    """
    try:
        with tempfile.TemporaryDirectory() as tmp:
            in_path = os.path.join(tmp, "frame_in.png")
            out_path = os.path.join(tmp, "frame_out.mp4")
            decoded_path = os.path.join(tmp, "frame_decoded.png")

            cv2.imwrite(in_path, frame)

            # Encode single frame as H.264 video
            subprocess.run([
                "ffmpeg", "-y",
                "-loop", "1", "-i", in_path,
                "-t", "0.1",
                "-vcodec", "libx264",
                "-crf", str(crf),
                "-preset", "ultrafast",
                out_path
            ], capture_output=True, timeout=10)

            # Decode first frame back
            subprocess.run([
                "ffmpeg", "-y",
                "-i", out_path,
                "-vframes", "1",
                decoded_path
            ], capture_output=True, timeout=10)

            if os.path.exists(decoded_path):
                decoded = cv2.imread(decoded_path)
                if decoded is not None:
                    return cv2.resize(decoded, (frame.shape[1], frame.shape[0]))
    except Exception:
        pass

    # Fallback: aggressive JPEG
    return jpeg_compress(frame, quality=40)


def perturb_frame(frame: np.ndarray) -> List[np.ndarray]:
    """
    Returns 5 perturbed variants of the input frame.
    These are fed through the model to compute prediction variance (fragility).

    Perturbations simulate real-world social media processing:
      1. JPEG compression (WhatsApp, Messenger)
      2. Gaussian noise (low-light, sensor)
      3. Gaussian blur (Instagram smoothing)
      4. Brightness shift (exposure variation)
      5. H.264 re-encode (video sharing platforms)
    """
    return [
        jpeg_compress(frame, quality=60),
        add_gaussian_noise(frame, sigma=10.0),
        apply_blur(frame, ksize=3),
        adjust_brightness(frame, delta=-25),
        h264_reencode(frame, crf=35),
    ]
