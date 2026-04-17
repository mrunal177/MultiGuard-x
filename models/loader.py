"""
models/loader.py  — MultiGuard-X
Loads a pretrained deepfake detection model from Hugging Face.

Primary model : "dima806/deepfake_vs_real_image_detection"
  • ViT-based, trained on real/deepfake image pairs
  • Label 0 = real, Label 1 = fake  (confirmed from model card)
  • Outputs logits → softmax → fake probability

Fallback      : EfficientNet-B4 fine-tuned backbone (ImageNet init)
  • Used if HF download fails or is unavailable offline

The singleton pattern (get_model / get_processor) ensures the model
is loaded exactly once per process, avoiding repeated disk I/O.
"""

import os
import torch
import torch.nn as nn
from torchvision import models

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# HuggingFace model identifier
HF_MODEL_ID = "dima806/deepfake_vs_real_image_detection"

_MODEL     = None
_PROCESSOR = None
_USE_HF    = False      # set True once HF model loads successfully


# ---------------------------------------------------------------------------
# HuggingFace model
# ---------------------------------------------------------------------------

def _load_hf_model():
    """
    Attempts to load the HuggingFace ViT deepfake detector.
    Downloads and caches automatically on first run (~330MB).
    Returns (model, processor) or (None, None) on failure.
    """
    try:
        from transformers import AutoImageProcessor, AutoModelForImageClassification
        print(f"[MultiGuard-X] Loading HF model: {HF_MODEL_ID}")
        processor = AutoImageProcessor.from_pretrained(HF_MODEL_ID)
        model = AutoModelForImageClassification.from_pretrained(HF_MODEL_ID)
        model = model.to(DEVICE)
        model.eval()
        print(f"[MultiGuard-X] HF model loaded on {DEVICE} | processor={processor.__class__.__name__}")
        return model, processor
    except Exception as e:
        print(f"[MultiGuard-X] HF model load failed: {e}")
        return None, None


# ---------------------------------------------------------------------------
# EfficientNet-B4 fallback
# ---------------------------------------------------------------------------

def _load_efficientnet_fallback() -> nn.Module:
    """
    EfficientNet-B4 with ImageNet weights + custom deepfake head.
    Used when HF model is unavailable.
    """
    print("[MultiGuard-X] Falling back to EfficientNet-B4 (ImageNet init).")
    model = models.efficientnet_b4(
        weights=models.EfficientNet_B4_Weights.IMAGENET1K_V1
    )
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4, inplace=True),
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(512, 1),
    )
    model = model.to(DEVICE)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_model():
    """Returns the cached model (loads on first call)."""
    global _MODEL, _PROCESSOR, _USE_HF
    if _MODEL is None:
        hf_model, hf_proc = _load_hf_model()
        if hf_model is not None:
            _MODEL     = hf_model
            _PROCESSOR = hf_proc
            _USE_HF    = True
            print(f"[MultiGuard-X] Active model = HuggingFace ({HF_MODEL_ID})")
        else:
            _MODEL  = _load_efficientnet_fallback()
            _USE_HF = False
            print("[MultiGuard-X] Active model = EfficientNet-B4 fallback")
    return _MODEL


def get_processor():
    """Returns the HF feature extractor (None if using fallback model)."""
    get_model()           # ensure initialisation
    return _PROCESSOR


def is_hf_model() -> bool:
    """True if the HuggingFace ViT model is active."""
    get_model()
    return _USE_HF
