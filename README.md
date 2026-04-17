# MultiGuard-X 🛡
### Trust-Aware Media Verification System
**AxiomIVE 2.0 · ACM-W CCEW · Multimedia Innovations Track**

---

## What it does

MultiGuard-X verifies media across **three trust dimensions**:

| Dimension | Question | Method |
|---|---|---|
| **Authenticity** | Where is it manipulated? | Temporal localisation via EfficientNet / HF ViT |
| **Reliability** | Can we trust the detection? | Adversarial fragility score R = Var(s₁..s₅) |
| **Context** | Is real media being misused? | OCR + SBERT semantic similarity |

---

## Setup

```bash
# 1. Clone / copy this folder
cd multiguardx

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Install FFmpeg for H.264 fragility perturbation
#    Ubuntu:  sudo apt-get install ffmpeg
#    Mac:     brew install ffmpeg
#    Windows: https://ffmpeg.org/download.html

# 5. Run the app
streamlit run app.py
```

The HuggingFace model (`dima806/deepfake_vs_real_image_detection`) downloads
automatically (~330MB) on first run and is cached in `~/.cache/huggingface/`.

---

## Project structure

```
multiguardx/
├── app.py              ← Streamlit UI (run this)
├── core.py             ← Analysis orchestrator
├── requirements.txt
├── models/
│   ├── loader.py       ← HF ViT model + EfficientNet fallback  [UPGRADED]
│   └── detector.py     ← predict_frame() routing               [UPGRADED]
└── utils/
    ├── face.py         ← MediaPipe face detection + preprocessing
    ├── gradcam.py      ← GradCAM heatmap generation
    ├── perturb.py      ← 5-perturbation fragility variants
    ├── timeline.py     ← Temporal smoothing + plot
    └── video.py        ← Frame extraction
```

---

## Model

**Primary:** `dima806/deepfake_vs_real_image_detection` (HuggingFace)
- ViT-based architecture
- Trained on real vs deepfake image pairs
- Outputs softmax probabilities: `[P(real), P(fake)]`
- Fake probability = `softmax(logits)[fake_idx]`

**Fallback:** EfficientNet-B4 (ImageNet pretrained)
- Used if HF model is unavailable
- Scores are less calibrated but pipeline remains functional

---

## Outputs

| File | Description |
|---|---|
| `outputs/timeline.png` | Temporal manipulation map (2-panel: score curve + fragility) |
| `outputs/gradcam_segment_*.png` | GradCAM heatmaps for each fake segment |
| `outputs/analysis_result.json` | Full structured result |

---

## CLI usage (no UI)

```python
from core import analyze_video
result = analyze_video("your_video.mp4", run_gradcam=True)
print(result["verdict"])
print(result["segments"])
```
