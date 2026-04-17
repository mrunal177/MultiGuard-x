"""
models/detector.py  — MultiGuard-X
predict_frame() — heart of the detection module.

Routing logic:
  • HF ViT model  → PIL image → AutoFeatureExtractor → softmax → fake prob
  • EfficientNet  → full frame tensor → sigmoid → fake prob

The detector now uses full frames directly. MediaPipe face detection is not
used in the inference path because it was unreliable on the target videos.
"""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import cv2

from models.loader import get_model, get_processor, is_hf_model, DEVICE
from utils.face import preprocess_full_frame


# ---------------------------------------------------------------------------
# HF inference path
# ---------------------------------------------------------------------------

def _get_fake_class_index(model) -> int:
    """Resolve the class index corresponding to 'fake'."""
    id2label = getattr(model.config, "id2label", {}) or {}
    for k, v in id2label.items():
        if "fake" in str(v).lower():
            return int(k)

    label2id = getattr(model.config, "label2id", {}) or {}
    for k, v in label2id.items():
        if "fake" in str(k).lower():
            return int(v)

    # Safe fallback for this model card (0=real, 1=fake)
    return 1


def _hf_resize_kwargs(processor) -> dict:
    """
    Build explicit resize kwargs for HF processors to keep input shapes stable.
    Most image classifiers for this checkpoint expect 224x224.
    """
    size = getattr(processor, "size", None)
    if isinstance(size, dict):
        h = int(size.get("height", size.get("shortest_edge", 224)))
        w = int(size.get("width", h))
    elif isinstance(size, int):
        h = w = int(size)
    else:
        h = w = 224
    return {"do_resize": True, "size": {"height": h, "width": w}}


def _predict_hf(frame: np.ndarray) -> float:
    """
    Runs inference using the HuggingFace ViT model.
    Returns fake probability as float in [0, 1].

    Label mapping for dima806/deepfake_vs_real_image_detection:
      id2label = {0: 'Real', 1: 'Fake'}
    Fake probability = softmax(logits)[fake_idx]
    """
    model     = get_model()
    processor = get_processor()

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)

    inputs = processor(
        images=pil_img,
        return_tensors="pt",
        **_hf_resize_kwargs(processor),
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits       # (1, num_classes)
        probs  = F.softmax(logits, dim=-1)    # (1, num_classes)

    fake_idx = _get_fake_class_index(model)

    return float(probs[0, fake_idx].item())


# ---------------------------------------------------------------------------
# EfficientNet inference path
# ---------------------------------------------------------------------------

def _predict_efficientnet(frame: np.ndarray) -> float:
    """
    Runs inference using the EfficientNet-B4 fallback model.
    Returns fake probability via sigmoid.
    """
    model = get_model()

    tensor = preprocess_full_frame(frame)

    with torch.no_grad():
        logit = model(tensor)                       # (1, 1)
        score = torch.sigmoid(logit).item()

    return float(score)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def predict_frame(frame: np.ndarray) -> dict:
    """
    Runs deepfake detection on a single BGR video frame.

    Returns dict:
        score      (float) : fake probability in [0, 1]
        face_found (bool)  : always False because face detection is disabled
        bbox       (tuple) : always None
        face_crop  (np.ndarray | None) : always None
    """
    if is_hf_model():
        score = _predict_hf(frame)
    else:
        score = _predict_efficientnet(frame)

    return {
        "score":      score,
        "face_found": False,
        "bbox":       None,
        "face_crop":  None,
    }


def predict_batch(frames: list) -> list:
    """
    Runs predict_frame on a list of frames with a progress indicator.
    Returns list of result dicts in the same order.
    """
    if not frames:
        return []

    n = len(frames)
    results = []
    score_log_every = 10

    if is_hf_model():
        model = get_model()
        processor = get_processor()
        fake_idx = _get_fake_class_index(model)
        resize_kwargs = _hf_resize_kwargs(processor)
        batch_size = 16

        print(f"[detector] Active model: HuggingFace ({model.__class__.__name__}) | fake_idx={fake_idx}")

        for start in range(0, n, batch_size):
            chunk = frames[start:start + batch_size]
            images = []
            for frame in chunk:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                images.append(Image.fromarray(rgb))

            inputs = processor(
                images=images,
                return_tensors="pt",
                **resize_kwargs,
            )
            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

            with torch.no_grad():
                logits = model(**inputs).logits                    # (B, C)
                probs = F.softmax(logits, dim=-1)[:, fake_idx]     # (B,)

            chunk_scores = probs.detach().cpu().tolist()
            for local_i, score in enumerate(chunk_scores):
                idx = start + local_i
                r = {
                    "score": float(score),
                    "face_found": False,
                    "bbox": None,
                    "face_crop": None,
                }
                results.append(r)
                if (idx + 1) % score_log_every == 0 or (idx + 1) == n:
                    print(
                        f"  [detector] {idx+1}/{n} frames "
                        f"| score: {r['score']:.3f} "
                        "| source: full-frame"
                    )
    else:
        print("[detector] Active model: EfficientNet-B4 fallback")
        for i, frame in enumerate(frames):
            score = _predict_efficientnet(frame)
            r = {
                "score": float(score),
                "face_found": False,
                "bbox": None,
                "face_crop": None,
            }
            results.append(r)
            if (i + 1) % score_log_every == 0 or (i + 1) == n:
                print(
                    f"  [detector] {i+1}/{n} frames "
                    f"| score: {r['score']:.3f} "
                    "| source: full-frame"
                )

    # Sanity diagnostics for flat/non-informative outputs.
    scores = np.array([r["score"] for r in results], dtype=np.float32)
    score_std = float(scores.std())
    print(
        "[detector] score stats "
        f"| min={scores.min():.3f} max={scores.max():.3f} "
        f"| mean={scores.mean():.3f} std={score_std:.4f}"
    )
    if score_std < 0.01:
        print("[detector][WARN] Scores are nearly flat. If values stay around ~0.5, check model integration.")

    return results
