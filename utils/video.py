"""
utils/video.py
Extracts frames from a video file at a configurable FPS.
Person 1 owns this file.
"""

import cv2
import numpy as np
from typing import List, Tuple


def extract_frames(
    video_path: str,
    sample_fps: int = 5,
    max_frames: int = 300,
) -> Tuple[List[np.ndarray], float]:
    """
    Extracts frames from a video at `sample_fps` frames per second.

    Args:
        video_path:  Path to .mp4 / .avi / .mov file.
        sample_fps:  How many frames per second to sample.
                     5 is a good balance — captures motion without
                     being too slow on CPU.
        max_frames:  Hard cap to prevent memory issues on long videos.

    Returns:
        frames:      List of BGR numpy arrays.
        video_fps:   Original video FPS (used for timestamp calculation).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0:
        video_fps = 30.0  # fallback

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / video_fps

    # Compute which frame indices to sample
    interval = max(1, round(video_fps / sample_fps))
    frame_indices = list(range(0, total_frames, interval))[:max_frames]

    frames = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret and frame is not None:
            frames.append(frame)

    cap.release()

    print(f"[video] Extracted {len(frames)} frames from {duration_sec:.1f}s video "
          f"(original {video_fps:.1f} FPS, sampled at {sample_fps} FPS)")

    return frames, video_fps
