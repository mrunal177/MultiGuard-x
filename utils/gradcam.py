"""
utils/gradcam.py
Generates Grad-CAM heatmaps for the most suspicious frame in each fake segment.
Uses pytorch-grad-cam library hooked to EfficientNet-B4's last conv block.
Person 1 owns this file.
"""

import cv2
import numpy as np
import torch
import os
from PIL import Image

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget

from models.loader import get_model, is_hf_model, DEVICE
from utils.face import preprocess_face, preprocess_full_frame, crop_face

OUTPUT_DIR = "outputs"


class _FakeHead(torch.nn.Module):
    """
    Wrapper so GradCAM sees a standard (N, C) output.
    EfficientNet-B4's classifier outputs (N, 1) — we squeeze to (N,)
    so BinaryClassifierOutputTarget works correctly.
    """
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)          # (N, 1)
        return out.squeeze(-1)       # (N,)


def _get_target_layer():
    """Returns the last convolutional block of EfficientNet-B4."""
    model = get_model()
    # EfficientNet features[-1] is the final Conv2dNormActivation block
    if hasattr(model, "features"):
        return [model.features[-1]]
    raise RuntimeError(f"GradCAM target layer unavailable for model type: {model.__class__.__name__}")


def generate_gradcam(
    frame: np.ndarray,
    save_path: str = None,
    label: str = "suspicious"
) -> np.ndarray | None:
    """
    Generates a Grad-CAM heatmap overlay for a given frame.

    Args:
        frame:      BGR numpy array (raw frame or face crop).
        save_path:  If provided, saves the overlay PNG to this path.
        label:      Label string drawn on the saved image.

    Returns:
        visualization: BGR numpy array with heatmap overlaid, or None on error.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model = get_model()

    if is_hf_model():
        return None

    wrapped = _FakeHead(model)
    wrapped.eval()

    target_layers = _get_target_layer()

    result = crop_face(frame)
    if result is not None:
        face_bgr, _ = result
        tensor = preprocess_face(face_bgr)
        display_img = cv2.resize(face_bgr, (380, 380))
    else:
        tensor = preprocess_full_frame(frame)
        display_img = cv2.resize(frame, (380, 380))

    # Normalise display image to [0,1] float32 for show_cam_on_image
    display_rgb = cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB)
    display_float = display_rgb.astype(np.float32) / 255.0

    try:
        with GradCAM(model=wrapped, target_layers=target_layers) as cam:
            targets = [BinaryClassifierOutputTarget(0)]   # class 0 = fake
            grayscale_cam = cam(
                input_tensor=tensor,
                targets=targets
            )[0]  # shape: (H, W)

        visualization_rgb = show_cam_on_image(
            display_float,
            grayscale_cam,
            use_rgb=True
        )
        visualization_bgr = cv2.cvtColor(visualization_rgb, cv2.COLOR_RGB2BGR)

        # Draw label
        cv2.putText(
            visualization_bgr,
            label,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA
        )

        if save_path:
            cv2.imwrite(save_path, visualization_bgr)
            print(f"[gradcam] Saved heatmap → {save_path}")

        return visualization_bgr

    except Exception as e:
        print(f"[gradcam] Error generating heatmap: {e}")
        return None


def generate_segment_gradcams(
    frames: list,
    scores: list,
    segments: list,
    sample_fps: int = 5
) -> dict:
    """
    For each fake segment, finds the frame with the highest score
    and generates a Grad-CAM heatmap for it.

    Args:
        frames:     List of BGR frames.
        scores:     List of per-frame fake scores (same length as frames).
        segments:   List of (label, start_idx, end_idx) tuples.
        sample_fps: FPS used during frame extraction (for timestamp display).

    Returns:
        dict mapping segment index → saved heatmap path
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    heatmap_paths = {}

    fake_segments = [
        (i, seg) for i, seg in enumerate(segments)
        if seg[0] == "FAKE"
    ]

    if not fake_segments:
        print("[gradcam] No fake segments found — no heatmaps generated.")
        return heatmap_paths

    for seg_idx, (label, start, end) in fake_segments:
        segment_scores = scores[start:end + 1]
        peak_offset = int(np.argmax(segment_scores))
        peak_frame_idx = start + peak_offset
        peak_frame = frames[peak_frame_idx]
        peak_score = scores[peak_frame_idx]

        start_sec = round(start / sample_fps, 1)
        end_sec = round(end / sample_fps, 1)

        label_str = (
            f"FAKE {start_sec}s-{end_sec}s | score: {peak_score:.2f}"
        )

        save_path = os.path.join(
            OUTPUT_DIR,
            f"gradcam_segment_{seg_idx}_{start_sec}s_{end_sec}s.png"
        )

        generate_gradcam(peak_frame, save_path=save_path, label=label_str)
        heatmap_paths[seg_idx] = save_path

    return heatmap_paths


def generate_top_evidence_gradcams(
    frames: list,
    scores: list,
    sample_fps: int = 5,
    top_n: int = 5,
) -> list:
    """
    Generates Grad-CAM evidence for the globally highest fake-score frames.

    Returns:
        List[dict] with keys:
            - frame_idx
            - timestamp_sec
            - score
            - original_path
            - heatmap_path
            - interpretation
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if not frames or not scores:
        return []

    n = min(len(frames), len(scores))
    if n == 0:
        return []

    top_n = max(1, min(int(top_n), 5, n))
    ranked_indices = sorted(range(n), key=lambda i: float(scores[i]), reverse=True)[:top_n]
    evidence = []

    for rank, idx in enumerate(ranked_indices):
        frame = frames[idx]
        score = float(scores[idx])
        ts = round(idx / sample_fps, 2)

        original_path = os.path.join(OUTPUT_DIR, f"evidence_{rank+1}_idx{idx}_orig.png")
        heatmap_path = os.path.join(OUTPUT_DIR, f"evidence_{rank+1}_idx{idx}_heatmap.png")

        cv2.imwrite(original_path, frame)
        generate_gradcam(
            frame=frame,
            save_path=heatmap_path,
            label=f"t={ts}s | score={score:.2f}",
        )

        interpretation = "High manipulation signal" if score >= 0.70 else (
            "Moderate manipulation signal" if score >= 0.55 else "Weak manipulation signal"
        )
        evidence.append(
            {
                "frame_idx": idx,
                "timestamp_sec": ts,
                "score": score,
                "original_path": original_path,
                "heatmap_path": heatmap_path,
                "interpretation": interpretation,
            }
        )

    return evidence
