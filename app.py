"""
app.py  —  MultiGuard-X  |  Trust-Aware Media Verification System
Run with:  streamlit run app.py

UI Design: Evidence-first. Answers three questions:
  1. What does the visual model see?
  2. Where does the signal appear over time?
  3. Do context and audio support the claim?
"""

import streamlit as st
import numpy as np
import html
import os, sys, json, tempfile, time

# ── page config (must be first Streamlit call) ──────────────────────────────
st.set_page_config(
    page_title="MultiGuard-X",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

sys.path.insert(0, os.path.dirname(__file__))

# ── custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,300;14..32,400;14..32,500;14..32,600;14..32,700;14..32,800&display=swap');

* {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #F8FAFC 0%, #F1F5F9 100%);
}

/* Hide default Streamlit elements */
#MainMenu, footer, header {
    visibility: hidden;
}

.block-container {
    padding-top: 1rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
    border-right: none;
    padding: 1.5rem;
}

section[data-testid="stSidebar"] .stMarkdown {
    margin-bottom: 0.5rem;
}

/* Sidebar text colors - keep controls readable on the dark panel */
section[data-testid="stSidebar"] .stMarkdown div,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span {
    color: #E2E8F0 !important;
}

section[data-testid="stSidebar"] .stSlider label {
    color: #CBD5E1 !important;
}

section[data-testid="stSidebar"] .st-emotion-cache-1y4p8pa {
    color: #F1F5F9 !important;
}

/* Card components */
.glass-card {
    background: rgba(255,255,255,0.95);
    backdrop-filter: blur(10px);
    border-radius: 8px;
    border: 1px solid rgba(226, 232, 240, 0.6);
    box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05), 0 2px 4px -1px rgba(0,0,0,0.03);
    transition: all 0.2s ease;
    padding: 1.5rem;
}

.glass-card:hover {
    box-shadow: 0 10px 15px -3px rgba(0,0,0,0.08), 0 4px 6px -2px rgba(0,0,0,0.04);
}

/* Metric tiles */
.metric-tile {
    background: white;
    border-radius: 8px;
    border: 1px solid #E2E8F0;
    padding: 1.25rem;
    transition: all 0.2s ease;
}

.metric-tile:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 25px -6px rgba(0,0,0,0.1);
}

.metric-label {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748B;
    margin-bottom: 0.5rem;
}

.metric-value {
    font-size: 2rem;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.2;
    margin-bottom: 0.25rem;
}

.metric-sub {
    font-size: 0.7rem;
    color: #94A3B8;
    margin-top: 0.5rem;
}

/* Verdict panel */
.verdict-panel {
    background: white;
    border-radius: 8px;
    border: 1px solid #E2E8F0;
    overflow: hidden;
    position: relative;
}

.verdict-strip {
    height: 4px;
    width: 100%;
}

.verdict-content {
    padding: 1.5rem;
}

/* Badges */
.badge {
    display: inline-flex;
    align-items: center;
    padding: 0.25rem 0.75rem;
    border-radius: 9999px;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.025em;
    text-transform: uppercase;
}

.badge-fake {
    background: #FEE2E2;
    color: #DC2626;
}

.badge-real {
    background: #DCFCE7;
    color: #16A34A;
}

.badge-uncertain {
    background: #FEF3C7;
    color: #D97706;
}

.badge-high {
    background: #DCFCE7;
    color: #16A34A;
}

.badge-medium {
    background: #FEF3C7;
    color: #D97706;
}

.badge-low {
    background: #FEE2E2;
    color: #DC2626;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.6rem 1rem;
    font-weight: 600;
    font-size: 0.9rem;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(15,23,42,0.15);
}

/* Upload area - ENHANCED VISIBILITY */
.upload-area {
    border: 3px dashed #3B82F6;
    border-radius: 8px;
    padding: 3rem;
    text-align: center;
    background: linear-gradient(135deg, #FFFFFF 0%, #F8FAFC 100%);
    transition: all 0.3s ease;
    cursor: pointer;
    margin: 1rem 0;
}

.upload-area:hover {
    border-color: #0F172A;
    background: #FFFFFF;
    transform: scale(1.01);
    box-shadow: 0 10px 25px -5px rgba(0,0,0,0.1);
}

/* File uploader customization */
.stFileUploader {
    margin: 1rem 0;
}

.stFileUploader > div:first-child {
    background: transparent !important;
}

.stFileUploader label {
    font-size: 1rem !important;
    font-weight: 600 !important;
    color: #0F172A !important;
    margin-bottom: 0.5rem !important;
}

/* Make the upload button more visible */
div[data-testid="stFileUploader"] button {
    background: linear-gradient(135deg, #3B82F6 0%, #2563EB 100%) !important;
    color: white !important;
    border: none !important;
    padding: 0.5rem 1rem !important;
    font-weight: 600 !important;
}

div[data-testid="stFileUploader"] button:hover {
    background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%) !important;
    transform: translateY(-1px);
}

/* Tables */
.segment-table {
    width: 100%;
    border-collapse: collapse;
}

.segment-table th {
    text-align: left;
    padding: 0.75rem;
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748B;
    border-bottom: 1px solid #E2E8F0;
}

.segment-table td {
    padding: 0.75rem;
    font-size: 0.85rem;
    color: #334155;
    border-bottom: 1px solid #F1F5F9;
}

/* Progress bar */
.stProgress > div > div {
    background: linear-gradient(90deg, #0F172A, #3B82F6);
}

/* Dividers */
.custom-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, #E2E8F0, transparent);
    margin: 2rem 0;
}

/* Section headers */
.section-header {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #64748B;
    margin-bottom: 1rem;
}

.section-title {
    font-size: 1.5rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 0.5rem;
}

/* Info boxes */
.info-box {
    background: #F8FAFC;
    border-left: 3px solid #3B82F6;
    padding: 1rem;
    border-radius: 8px;
    margin: 1rem 0;
}

/* Slider labels - ensure visibility */
.stSlider label {
    color: #334155 !important;
    font-weight: 500 !important;
}

/* Number input labels */
.stNumberInput label {
    color: #334155 !important;
    font-weight: 500 !important;
}

/* Toggle labels */
.stCheckbox label {
    color: #334155 !important;
    font-weight: 500 !important;
}

section[data-testid="stSidebar"] textarea,
section[data-testid="stSidebar"] input {
    background: #FFFFFF !important;
    color: #0F172A !important;
    border: 1px solid #CBD5E1 !important;
}

section[data-testid="stSidebar"] textarea::placeholder,
section[data-testid="stSidebar"] input::placeholder {
    color: #64748B !important;
    opacity: 1 !important;
}

section[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] * {
    color: #E2E8F0 !important;
}

/* Log messages */
.log-message {
    background: #F8FAFC;
    border-left: 3px solid #3B82F6;
    padding: 0.75rem 1rem;
    font-family: 'Monaco', 'Courier New', monospace;
    font-size: 0.7rem;
    color: #1E293B;
    margin: 0.5rem 0;
    border-radius: 8px;
}

/* Responsive adjustments */
@media (max-width: 768px) {
    .metric-value {
        font-size: 1.5rem;
    }
}
</style>
""", unsafe_allow_html=True)


# ────────────────────────────────────────────────────────────────────────────
# Interpretation helpers (convert numbers → plain English)
# ────────────────────────────────────────────────────────────────────────────

def interpret_score(avg_score: float) -> str:
    if avg_score > 0.75:
        return "Strong visual manipulation signal detected"
    elif avg_score > 0.55:
        return "Moderate visual manipulation signal present"
    elif avg_score > 0.40:
        return "Mixed visual signal; review the timeline"
    else:
        return "Low visual manipulation signal"

def interpret_reliability(reliability: str) -> str:
    return {
        "High":   "Stable under perturbation checks",
        "Medium": "Some variation under distortion",
        "Low":    "Sensitive to noise and compression",
    }.get(reliability, "Reliability unknown")

def interpret_verdict(verdict: str, score: float) -> tuple[str, str, str]:
    """Returns (display_label, confidence_label, accent_color)."""
    if verdict == "Manipulated":
        conf = "High" if score > 0.75 else "Medium"
        return "Manipulated", conf, "#DC2626"
    if verdict == "Misleading Context":
        return "Misleading Context", "Medium", "#D97706"
    if verdict == "Authentic":
        conf = "High" if score < 0.30 else "Medium"
        return "Authentic", conf, "#16A34A"
    return "Uncertain", "Low", "#D97706"

def seg_plain_text(label: str, start_t: float, end_t: float) -> str:
    if label == "FAKE":
        return f"Potential manipulation signal from {start_t:.1f}s to {end_t:.1f}s"
    elif label == "REAL":
        return f"Low manipulation signal from {start_t:.1f}s to {end_t:.1f}s"
    else:
        return f"Ambiguous signal from {start_t:.1f}s to {end_t:.1f}s"

def seg_css_class(label: str) -> str:
    return {"FAKE": "fake-seg", "REAL": "real-seg", "UNCERTAIN": "uncert-seg"}.get(label, "")

def display_segment_label(label: str) -> str:
    return {"FAKE": "High Signal", "REAL": "Low Signal", "UNCERTAIN": "Ambiguous"}.get(label, label)

def pill_class(label: str) -> str:
    return {"FAKE": "badge-fake", "REAL": "badge-real", "UNCERTAIN": "badge-uncertain"}.get(label, "")

def color_for_label(label: str) -> str:
    return {"FAKE": "#DC2626", "REAL": "#16A34A", "UNCERTAIN": "#D97706"}.get(label, "#64748B")

def fmt_time(s: float) -> str:
    m = int(s // 60); sec = s - m * 60
    return f"{m}:{sec:05.2f}" if m else f"{sec:.2f}s"

def get_reliability(fragility: float) -> str:
    if fragility < 0.005:   return "High"
    elif fragility < 0.015: return "Medium"
    else:                   return "Low"


def run_pipeline(media_path: str, claim_text: str) -> dict:
    """
    UI adapter around the core trust-analysis engine.
    """
    import utils.timeline as tl_module
    tl_module.FAKE_THRESHOLD = fake_thresh
    tl_module.REAL_THRESHOLD = real_thresh
    from core import analyze_video
    from models.loader import is_hf_model
    from utils.timeline import get_segments

    core_result = analyze_video(
        media_path,
        claim_text=claim_text,
        run_gradcam=run_gradcam,
        sample_fps=sample_fps,
        max_frames=max_frames,
        run_fragility=run_fragility,
    )

    timeline_data = {
        "raw_scores": core_result["raw_scores"],
        "smooth_scores": core_result["smooth_scores"],
        "labels": core_result["labels"],
        "path": core_result["timeline_path"],
    }

    return {
        "p_fake": core_result["p_fake"],
        "fragility": core_result["fragility"],
        "context_sim": core_result["context_sim"],
        "context_flag": core_result["context_flag"],
        "audio_text": core_result.get("audio_text", ""),
        "sync_score": core_result.get("sync_score", 0.0),
        "sync_details": core_result.get("sync_details", {}),
        "file_hash": core_result.get("file_hash", ""),
        "explanation": core_result.get("explanation", ""),
        "verdict": core_result["verdict"],
        "timeline": timeline_data,
        "segments": get_segments(core_result["labels"]),
        "frames": core_result.get("frames", []),
        "visual_source": core_result.get("visual_source", "full_frame"),
        "video_fps": core_result["video_fps"],
        "fragility_scores": core_result["fragility_scores"],
        "heatmap_evidence": core_result.get("heatmap_evidence", []),
        "model_name": "HuggingFace" if is_hf_model() else "EfficientNet-B4 (fallback)",
    }


# ────────────────────────────────────────────────────────────────────────────
# Sidebar
# ────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style="text-align: center; margin-bottom: 1.5rem;">
        <div style="font-size: 2rem; margin-bottom: 0.25rem;">🛡️</div>
        <div style="font-size: 1.25rem; font-weight: 800; color: white;">MultiGuard-X</div>
        <div style="font-size: 0.6rem; color: #94A3B8; letter-spacing: 0.1em;">MULTIMODAL TRUST ANALYZER</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="custom-divider" style="background: linear-gradient(90deg, transparent, #334155, transparent);"></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-header" style="color: #94A3B8;">Pipeline</div>', unsafe_allow_html=True)
    sample_fps    = st.slider("Frame sampling rate", 1, 10, 5, help="Frames per second to analyze. Higher values improve temporal detail and increase runtime.")
    max_frames    = st.slider("Frame limit", 50, 500, 200, help="Caps processing for long videos.")
    run_gradcam   = st.toggle("Generate attention evidence", value=True)
    run_fragility = st.toggle("Run robustness check", value=True)

    st.markdown('<div class="section-header" style="color: #94A3B8;">Decision Thresholds</div>', unsafe_allow_html=True)
    fake_thresh = st.slider("Manipulated threshold", 0.40, 0.90, 0.55, 0.01)
    real_thresh = st.slider("Authentic threshold", 0.10, 0.50, 0.40, 0.01)
    st.markdown('<div class="section-header" style="color: #94A3B8;">Claim Context</div>', unsafe_allow_html=True)
    claim_text = st.text_area(
        "Claim or caption to verify",
        placeholder='Example: "Flood in Chennai, August 2025"',
        height=90,
        help="Optional. Used with OCR and audio transcript evidence.",
        label_visibility="visible",
    )

    st.markdown('<div class="custom-divider" style="background: linear-gradient(90deg, transparent, #334155, transparent);"></div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size: 0.65rem; color: #94A3B8; text-align: center; line-height: 1.5;">
        Evidence-aware analysis<br>
        Visual · temporal · context · audio
    </div>
    """, unsafe_allow_html=True)


# ────────────────────────────────────────────────────────────────────────────
# Main header
# ────────────────────────────────────────────────────────────────────────────

col1, col2 = st.columns([3, 1])
with col1:
    st.markdown("""
    <div class="section-title">MultiGuard-X Trust Analyzer</div>
    <div style="font-size: 0.85rem; color: #64748B; margin-bottom: 1rem;">
        Multimodal evidence for visual manipulation, context, and audio-video consistency
    </div>
    """, unsafe_allow_html=True)
with col2:
    st.markdown("""
    <div style="background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%); 
                color: white; padding: 0.5rem 1rem; border-radius: 8px; 
                text-align: center; font-size: 0.7rem; font-weight: 600;">
        READY
    </div>
    """, unsafe_allow_html=True)

st.markdown("""
<div style="display: flex; gap: 1rem; margin-bottom: 2rem; flex-wrap: wrap;">
    <div style="background: white; padding: 0.5rem 1rem; border-radius: 8px; font-size: 0.75rem; color: #334155;">
        Visual signal
    </div>
    <div style="background: white; padding: 0.5rem 1rem; border-radius: 8px; font-size: 0.75rem; color: #334155;">
        Timeline evidence
    </div>
    <div style="background: white; padding: 0.5rem 1rem; border-radius: 8px; font-size: 0.75rem; color: #334155;">
        Context consistency
    </div>
</div>
""", unsafe_allow_html=True)


# ────────────────────────────────────────────────────────────────────────────
# FILE UPLOAD SECTION - PROMINENT AND CLEAR
# ────────────────────────────────────────────────────────────────────────────

st.markdown('<div class="section-header">Upload Media</div>', unsafe_allow_html=True)

# Create a prominent upload area
uploaded = st.file_uploader(
    "Choose a video file",
    type=["mp4", "avi", "mov", "mkv"],
    help="Supported formats: MP4, AVI, MOV, and MKV.",
    label_visibility="visible"
)

# Show upload status
if uploaded is not None:
    st.success(f"File ready: {uploaded.name}")
    st.markdown(f"""
    <div style="background: #DCFCE7; padding: 0.75rem; border-radius: 8px; margin: 0.5rem 0 1rem 0;">
        <div style="color: #166534; font-size: 0.85rem;">
            Size: {uploaded.size/1024:.1f} KB
        </div>
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="upload-area">
        <div style="font-size: 3rem; margin-bottom: 1rem;">🎬</div>
        <div style="font-size: 1.1rem; font-weight: 600; color: #0F172A; margin-bottom: 0.5rem;">
            Upload a video to begin
        </div>
        <div style="font-size: 0.8rem; color: #64748B; margin-bottom: 1rem;">
            Supported formats: MP4, AVI, MOV, MKV
        </div>
        <div style="display: flex; gap: 1rem; justify-content: center; flex-wrap: wrap;">
            <span style="background: #F1F5F9; padding: 0.25rem 0.75rem; border-radius: 6px; font-size: 0.7rem; color: #334155;">Visual manipulation</span>
            <span style="background: #F1F5F9; padding: 0.25rem 0.75rem; border-radius: 6px; font-size: 0.7rem; color: #334155;">Timeline localization</span>
            <span style="background: #F1F5F9; padding: 0.25rem 0.75rem; border-radius: 6px; font-size: 0.7rem; color: #334155;">Context and audio</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ────────────────────────────────────────────────────────────────────────────
# No upload state - show message and stop
# ────────────────────────────────────────────────────────────────────────────

if uploaded is None:
    st.markdown("""
    <div style="text-align: center; padding: 2rem; color: #64748B;">
        <div style="font-size: 1rem;">Upload a video file above to start the analysis.</div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()


# ────────────────────────────────────────────────────────────────────────────
# Save uploaded file → temp path
# ────────────────────────────────────────────────────────────────────────────

with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded.name)[1]) as tmp:
    tmp.write(uploaded.read())
    video_path = tmp.name

run_btn = st.button("Run Trust Analysis", type="primary", use_container_width=True)

if not run_btn:
    st.info("Ready when you are. Run the analysis to generate the report.")
    st.stop()


# ────────────────────────────────────────────────────────────────────────────
# Run pipeline
# ────────────────────────────────────────────────────────────────────────────

progress_bar = st.progress(0, text="Preparing evidence pipeline...")
log_box      = st.empty()
log_lines    = []

def log(msg: str):
    log_lines.append(msg)
    log_box.markdown(
        f"<div class='log-message'>{msg}</div>",
        unsafe_allow_html=True,
    )

try:
    log("Running evidence pipeline...")
    progress_bar.progress(20, text="Analyzing visual, temporal, context, and audio evidence...")
    result = run_pipeline(video_path, claim_text)
    frames = result["frames"]
    raw_scores = result["timeline"]["raw_scores"]
    smooth = result["timeline"]["smooth_scores"]
    labels = result["timeline"]["labels"]
    segments = result["segments"]
    timeline_path = result["timeline"]["path"]
    heatmap_evidence = result["heatmap_evidence"]
    model_name = result["model_name"]
    avg_frag = result["fragility"]
    fragility_scores = result["fragility_scores"]
    fused_verdict = result["verdict"]
    context_sim = result["context_sim"]
    context_flag = result["context_flag"]
    p_fake = result["p_fake"]

    progress_bar.progress(100, text="Analysis complete")
    log("Analysis complete")
    time.sleep(0.4)
    progress_bar.empty()
    log_box.empty()

except Exception as e:
    st.error(f"Pipeline error: {e}")
    import traceback; st.code(traceback.format_exc())
    st.stop()


# ────────────────────────────────────────────────────────────────────────────
# Compute summary
# ────────────────────────────────────────────────────────────────────────────

raw_scores_arr = np.array(raw_scores, dtype=np.float32)
calibrated_scores = 1.0 / (1.0 + np.exp(-(raw_scores_arr - 0.5) * 4.0))
avg_score = float(np.mean(calibrated_scores))
max_score = float(np.max(calibrated_scores))
score_std = float(np.std(calibrated_scores))
top_k_count = max(1, int(np.ceil(0.2 * len(calibrated_scores))))
top_k_avg = float(np.mean(np.sort(calibrated_scores)[-top_k_count:]))

window = max(5, min(10, len(calibrated_scores)))
if len(calibrated_scores) >= window:
    moving = np.convolve(calibrated_scores, np.ones(window) / window, mode="valid")
    local_spike = float(np.max(moving))
else:
    local_spike = max_score

combined_score = float(0.45 * avg_score + 0.35 * top_k_avg + 0.20 * max(max_score, local_spike))
if max_score > 0.75:
    combined_score = min(1.0, combined_score + 0.08)

print(
    f"[analytics] mean={avg_score:.3f} max={max_score:.3f} std={score_std:.4f} "
    f"top_k_avg={top_k_avg:.3f} spike={local_spike:.3f} combined={combined_score:.3f}"
)
if score_std < 0.01:
    print("[analytics][WARN] Flat signal detected (std < 0.01).")

fake_segs  = [s for s in segments if s[0] == "FAKE"]
reliability = get_reliability(avg_frag) if run_fragility else "N/A"
verdict = fused_verdict

display_label, confidence_label, accent_color = interpret_verdict(verdict, combined_score)
score_text = interpret_score(combined_score)
reliab_text   = interpret_reliability(reliability)
audio_transcript = html.escape(result.get("audio_text", "").strip() or "No speech transcript available.")
sync_details = result.get("sync_details", {}) or {}
sync_score = float(result.get("sync_score", 0.0))
sync_status = str(sync_details.get("status", "not available")).replace("_", " ").title()
file_hash = result.get("file_hash", "")
hash_preview = f"{file_hash[:16]}..." if file_hash else "Unavailable"
claim_display = html.escape(claim_text.strip() or "No claim provided")


# ════════════════════════════════════════════════════════════════════════════
# ZONE 1 — VERDICT BANNER
# ════════════════════════════════════════════════════════════════════════════

st.markdown('<div class="section-header">Final Assessment</div>', unsafe_allow_html=True)

col_left, col_right = st.columns([2, 1], gap="large")

with col_left:
    st.markdown(f"""
    <div class="verdict-panel">
        <div class="verdict-strip" style="background:{accent_color};"></div>
        <div class="verdict-content">
            <div style="font-size: 2.5rem; font-weight: 800; color: #0F172A; margin-bottom: 0.5rem;">
                {display_label}
            </div>
            <div style="display: flex; align-items: center; gap: 0.5rem; margin-bottom: 1rem;">
                <span class="badge badge-{confidence_label.lower()}">Signal confidence: {confidence_label}</span>
            </div>
            <div style="color: #475569; font-size: 0.9rem;">
                {score_text}
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

with col_right:
    st.markdown(f"""
    <div class="glass-card">
        <div class="metric-label">Visual Suspicion</div>
        <div class="metric-value">{combined_score:.3f}</div>
        <div class="metric-sub">0 = low signal · 1 = high signal</div>
        <div class="custom-divider" style="margin: 1rem 0;"></div>
        <div class="metric-label">Frames Analyzed</div>
        <div class="metric-value" style="font-size: 1.5rem;">{len(frames)}</div>
        <div class="metric-sub">{sample_fps} FPS · {model_name}</div>
        <div class="custom-divider" style="margin: 1rem 0;"></div>
        <div class="metric-label">Analysis Mode</div>
        <div class="metric-value" style="font-size: 1.5rem;">Full Frame</div>
        <div class="metric-sub">No face-detection dependency</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# ZONE 2 — 4 KEY METRICS
# ════════════════════════════════════════════════════════════════════════════

st.markdown('<div class="section-header">Evidence Metrics</div>', unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4, gap="medium")

with col1:
    auth_score = 1.0 - combined_score
    st.markdown(f"""
    <div class="metric-tile">
        <div class="metric-label">Authenticity</div>
        <div class="metric-value">{auth_score:.3f}</div>
        <div class="metric-sub">Higher means lower visual suspicion</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    rel_color = {"High": "#16A34A", "Medium": "#D97706", "Low": "#DC2626"}.get(reliability, "#64748B")
    st.markdown(f"""
    <div class="metric-tile">
        <div class="metric-label">Robustness</div>
        <div class="metric-value" style="color: {rel_color};">{reliability}</div>
        <div class="metric-sub">{reliab_text}</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    fake_count = len(fake_segs)
    st.markdown(f"""
    <div class="metric-tile">
        <div class="metric-label">Flagged Regions</div>
        <div class="metric-value" style="color: #DC2626;">{fake_count}</div>
        <div class="metric-sub">Timeline regions above threshold</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    var_label = "High" if score_std > 0.15 else "Moderate" if score_std > 0.07 else "Low"
    st.markdown(f"""
    <div class="metric-tile">
        <div class="metric-label">Signal Variation</div>
        <div class="metric-value">{score_std:.3f}</div>
        <div class="metric-sub">{var_label} frame-to-frame movement</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# ZONE 3 — TIMELINE
# ════════════════════════════════════════════════════════════════════════════

st.markdown('<div class="section-header">Temporal Evidence</div>', unsafe_allow_html=True)

st.markdown("""
<div class="glass-card">
    <div style="display: flex; gap: 1rem; margin-bottom: 1rem; flex-wrap: wrap;">
        <div><span class="badge badge-real">●</span> Low signal</div>
        <div><span class="badge badge-uncertain">●</span> Ambiguous</div>
        <div><span class="badge badge-fake">●</span> High signal</div>
    </div>
""", unsafe_allow_html=True)

if os.path.exists(timeline_path):
    st.image(timeline_path, use_container_width=True)
else:
    st.warning("Timeline plot not generated.")

st.markdown('</div>', unsafe_allow_html=True)
st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# ZONE 4 — SEGMENT TABLE
# ════════════════════════════════════════════════════════════════════════════

st.markdown('<div class="section-header">Timeline Segments</div>', unsafe_allow_html=True)

if not segments:
    st.info("No timeline segments were generated.")
else:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    
    for label, start, end in segments:
        start_t = round(start / sample_fps, 2)
        end_t = round(end / sample_fps, 2)
        badge_cls = pill_class(label)
        
        st.markdown(f"""
        <div style="display: flex; justify-content: space-between; align-items: center; 
                    padding: 1rem; border-bottom: 1px solid #E2E8F0;">
            <div style="display: flex; align-items: center; gap: 1rem;">
                <span class="badge {badge_cls}">{display_segment_label(label)}</span>
                <span style="font-family: monospace; font-size: 0.85rem; color: #334155;">
                    {start_t:.2f}s → {end_t:.2f}s
                </span>
            </div>
            <div style="font-size: 0.85rem; color: #475569;">
                {seg_plain_text(label, start_t, end_t)}
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# ZONE 5 — HEATMAPS & EVIDENCE
# ════════════════════════════════════════════════════════════════════════════

if heatmap_evidence:
    st.markdown('<div class="section-header">Visual Attention Evidence</div>', unsafe_allow_html=True)
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    
    cols = st.columns(2, gap="large")
    for i, ev in enumerate(heatmap_evidence[:4]):
        with cols[i % 2]:
            if os.path.exists(ev["original_path"]):
                st.image(ev["original_path"], caption=f"Frame @ {ev['timestamp_sec']:.2f}s", use_container_width=True)
            if os.path.exists(ev["heatmap_path"]):
                st.image(ev["heatmap_path"], caption=f"Attention map · score {ev['score']:.3f}", use_container_width=True)
            st.markdown(f"<div style='font-size: 0.75rem; color: #64748B; margin-top: 0.5rem;'>{ev['interpretation']}</div>", unsafe_allow_html=True)
            if i < len(heatmap_evidence[:4]) - 1:
                st.markdown('<div style="margin: 1rem 0;"></div>', unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# ZONE 6 — CONTEXT VERIFICATION
# ════════════════════════════════════════════════════════════════════════════

st.markdown('<div class="section-header">Context & Audio</div>', unsafe_allow_html=True)

col_ctx1, col_ctx2 = st.columns([2, 1], gap="large")

with col_ctx1:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="metric-label">Claim</div>
    <div style="font-size: 0.9rem; color: #334155; margin-bottom: 1rem;">
      {claim_display}
    </div>
    <div class="metric-label">Context Similarity</div>
    <div class="metric-value" style="font-size:1.6rem;">{context_sim:.3f}</div>
    """, unsafe_allow_html=True)
    if context_flag:
        st.markdown(
            "<div style='border-left:3px solid #DC2626;background:#FEE2E2;padding:1rem;border-radius:8px;'>"
            "<div style='font-weight:600;color:#DC2626;margin-bottom:0.4rem;'>Context mismatch</div>"
            "<div style='font-size:0.85rem;color:#7F1D1D;'>OCR/audio evidence is weak against the provided claim.</div>"
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div style='border-left:3px solid #16A34A;background:#DCFCE7;padding:1rem;border-radius:8px;'>"
            "<div style='font-weight:600;color:#16A34A;margin-bottom:0.4rem;'>Context appears consistent</div>"
            "<div style='font-size:0.85rem;color:#14532D;'>No strong context mismatch signal was detected.</div>"
            "</div>",
            unsafe_allow_html=True,
        )
    
    st.markdown('</div>', unsafe_allow_html=True)

with col_ctx2:
    st.markdown("""
    <div class="glass-card">
        <div class="metric-label">Evidence Channels</div>
        <div style="margin-top: 0.5rem;">
            <div style="display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.5rem;">
                <span style="color: #16A34A;">✓</span> <span style="font-size: 0.85rem; color: #334155;">On-screen text extraction</span>
            </div>
            <div style="display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.5rem;">
                <span style="color: #16A34A;">✓</span> <span style="font-size: 0.85rem; color: #334155;">Audio transcript check</span>
            </div>
            <div style="display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.5rem;">
                <span style="color: #16A34A;">✓</span> <span style="font-size: 0.85rem; color: #334155;">Claim similarity</span>
            </div>
            <div style="display: flex; align-items: center; gap: 0.5rem;">
                <span style="color: #16A34A;">✓</span> <span style="font-size: 0.85rem; color: #334155;">Audio-video consistency</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# FINAL TRUST SUMMARY
# ════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-header">Evidence Summary</div>', unsafe_allow_html=True)
st.markdown(f"""
<div class="glass-card">
  <div style="font-size:1rem;font-weight:700;color:#0F172A;margin-bottom:0.6rem;">Trust decision: {display_label}</div>
  <div style="font-size:0.9rem;color:#475569;line-height:1.6;">
    {html.escape(result.get("explanation", ""))}
  </div>
  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:0.75rem;margin-top:1rem;">
    <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;padding:0.85rem;">
      <div class="metric-label">Visual score</div>
      <div style="font-size:1.2rem;font-weight:800;color:#0F172A;">{p_fake:.3f}</div>
    </div>
    <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;padding:0.85rem;">
      <div class="metric-label">Fragility</div>
      <div style="font-size:1.2rem;font-weight:800;color:#0F172A;">{avg_frag:.5f}</div>
    </div>
    <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;padding:0.85rem;">
      <div class="metric-label">Context similarity</div>
      <div style="font-size:1.2rem;font-weight:800;color:#0F172A;">{context_sim:.3f}</div>
    </div>
    <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;padding:0.85rem;">
      <div class="metric-label">Sync score</div>
      <div style="font-size:1.2rem;font-weight:800;color:#0F172A;">{sync_score:.3f}</div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)
st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

st.markdown('<div class="section-header">Audio & Provenance</div>', unsafe_allow_html=True)
col_audio, col_sync = st.columns([2, 1], gap="large")

with col_audio:
    st.markdown(f"""
    <div class="glass-card">
      <div class="metric-label">Audio Transcript</div>
      <div style="font-size:0.9rem;color:#334155;line-height:1.6;min-height:5rem;white-space:pre-wrap;">{audio_transcript}</div>
      <div class="custom-divider" style="margin:1rem 0;"></div>
      <div class="metric-label">File Fingerprint</div>
      <div style="font-family:monospace;font-size:0.85rem;color:#334155;">{hash_preview}</div>
    </div>
    """, unsafe_allow_html=True)

with col_sync:
    st.markdown(f"""
    <div class="glass-card">
      <div class="metric-label">Audio-Video Sync</div>
      <div class="metric-value" style="font-size:1.8rem;">{sync_score:.3f}</div>
      <div class="metric-sub">Mouth/feature motion vs audio energy</div>
      <div class="custom-divider" style="margin:1rem 0;"></div>
      <div style="font-size:0.8rem;color:#334155;line-height:1.7;">
        Motion: <b>{sync_details.get("mouth_motion", 0):.2f}</b><br>
        Audio: <b>{sync_details.get("audio_energy", 0):.2f}</b><br>
        Correlation: <b>{sync_details.get("correlation", 0):.2f}</b><br>
        Samples: <b>{sync_details.get("samples", 0)}</b><br>
        Status: <b>{sync_status}</b>
      </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# ZONE 7 — EXPORT
# ════════════════════════════════════════════════════════════════════════════

st.markdown('<div class="section-header">Export Report</div>', unsafe_allow_html=True)

result_dict = {
    "verdict":            display_label,
    "confidence":         confidence_label,
    "summary":            score_text,
    "context_similarity": round(context_sim, 4),
    "context_flag":       context_flag,
    "audio_text":         result.get("audio_text", ""),
    "sync_score":         round(float(result.get("sync_score", 0.0)), 4),
    "sync_details":       result.get("sync_details", {}),
    "explanation":        result.get("explanation", ""),
    "file_hash":          result.get("file_hash", ""),
    "suspicion_score":    round(combined_score, 4),
    "reliability":        reliability,
    "reliability_detail": reliab_text,
    "fake_segments":      len(fake_segs),
    "visual_source":      result.get("visual_source", "full_frame"),
    "score_variation":    round(score_std, 4),
    "avg_score":          round(avg_score, 4),
    "max_score":          round(max_score, 4),
    "top_k_avg":          round(top_k_avg, 4),
    "avg_fragility":      round(avg_frag, 6) if run_fragility else None,
    "model_used":         model_name,
    "num_frames":         len(frames),
    "sample_fps":         sample_fps,
    "thresholds":         {"fake": fake_thresh, "real": real_thresh},
    "segments": [
        {
            "label":     lbl,
            "start_sec": round(s / sample_fps, 2),
            "end_sec":   round(e / sample_fps, 2),
            "duration":  round((e - s) / sample_fps, 2),
            "avg_score": round(float(np.mean(smooth[s:e+1])), 4),
            "plain":     seg_plain_text(lbl, round(s/sample_fps,1), round(e/sample_fps,1)),
        }
        for lbl, s, e in segments
    ],
}
st.download_button(
    label="Download JSON Report",
    data=json.dumps(result_dict, indent=2),
    file_name=f"multiguardx_{os.path.splitext(uploaded.name)[0]}.json",
    mime="application/json",
    use_container_width=True,
)

# Cleanup
try: os.unlink(video_path)
except: pass
