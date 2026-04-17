"""
core.py
MultiGuard-X — Person 1's complete analysis engine.
Orchestrates: frame extraction → detection → temporal localization
              → fragility scoring → Grad-CAM → structured output.

Person 2 will call analyze_video() and consume the returned dict.
"""
from utils.provenance import get_file_hash
import numpy as np
import os
import json
from typing import List, Tuple

from utils.video import extract_frames
from models.detector import predict_batch
from utils.timeline import smooth_scores, classify_scores, get_segments, plot_timeline
from utils.perturb import perturb_frame
from utils.gradcam import generate_segment_gradcams, generate_top_evidence_gradcams
from models.detector import predict_frame
from context import check_context

OUTPUT_DIR = "outputs"
SAMPLE_FPS = 5      # frames per second to sample from video


# ---------------------------------------------------------------------------
# Intensity + reliability labels
# ---------------------------------------------------------------------------

def get_intensity(score: float) -> str:
    if score > 0.80:
        return "Strong Fake"
    elif score > 0.65:
        return "Moderate Fake"
    elif score > 0.50:
        return "Weak Signal"
    else:
        return "Likely Real"

def generate_explanation(result):
    explanation = []

    if result.get("p_fake", 0) > 0.75:
        explanation.append("High visual manipulation detected.")

    if result.get("fragility_enabled", True) and result.get("fragility", 0) < 0.01:
        explanation.append("Model predictions are stable.")

    if result.get("context_flag", False):
        explanation.append("Context does not match the claim.")

    if result.get("sync_score", 1) < 0.3:
        explanation.append("Audio-visual mismatch detected.")

    if not explanation:
        explanation.append("No strong anomalies detected.")

    return " ".join(explanation)

def get_reliability(fragility: float) -> str:
    if fragility < 0.005:
        return "High"
    elif fragility < 0.015:
        return "Medium"
    else:
        return "Low"


def get_overall_verdict(avg_score: float, fragility: float) -> str:
    reliability = get_reliability(fragility)
    if avg_score > 0.60:
        base = "FAKE"
    elif avg_score < 0.40:
        base = "REAL"
    else:
        base = "UNCERTAIN"

    return f"{base} (Reliability: {reliability})"


# ---------------------------------------------------------------------------
# Fragility computation
# ---------------------------------------------------------------------------

def compute_fragility(frames: List[np.ndarray], sample_every: int = 3) -> List[float]:
    """
    Computes per-frame fragility scores.

    To keep runtime manageable, only samples every `sample_every` frames
    for perturbation testing, then interpolates the rest.

    Fragility = Var(scores across 5 perturbations).
    High variance → model is unstable on this frame → low reliability.
    """
    n = len(frames)
    fragility_scores = [0.0] * n

    sampled_indices = list(range(0, n, sample_every))

    print(f"[fragility] Computing fragility on {len(sampled_indices)} sampled frames...")

    for idx in sampled_indices:
        frame = frames[idx]
        perturbed_variants = perturb_frame(frame)
        p_scores = [predict_frame(p)["score"] for p in perturbed_variants]
        fragility_scores[idx] = float(np.var(p_scores))

    # Linear interpolation between sampled indices
    for i in range(n):
        if fragility_scores[i] == 0.0 and i not in sampled_indices:
            # Find nearest sampled neighbours
            prev_idx = max([j for j in sampled_indices if j <= i], default=0)
            next_idx = min([j for j in sampled_indices if j >= i], default=n - 1)
            if prev_idx == next_idx:
                fragility_scores[i] = fragility_scores[prev_idx]
            else:
                alpha = (i - prev_idx) / (next_idx - prev_idx)
                fragility_scores[i] = (
                    (1 - alpha) * fragility_scores[prev_idx]
                    + alpha * fragility_scores[next_idx]
                )

    return fragility_scores


# ---------------------------------------------------------------------------
# Main analysis function
# ---------------------------------------------------------------------------

def analyze_video(
    video_path: str,
    claim_text: str = "",
    run_gradcam: bool = True,
    sample_fps: int = SAMPLE_FPS,
    max_frames: int = 300,
    run_fragility: bool = True,
) -> dict:
    """
    Full MultiGuard-X analysis pipeline.

    Args:
        video_path:   Path to input video file.
        run_gradcam:  Whether to generate Grad-CAM heatmaps (slightly slower).
        sample_fps:   Frames per second to sample from the video.
        max_frames:   Maximum number of frames to process.
        run_fragility: Whether to compute perturbation-based fragility.

    Returns:
        Structured result dict (consumed by Person 2's UI / fusion layer).
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"\n{'='*55}")
    print(f"  MultiGuard-X Analysis: {os.path.basename(video_path)}")
    print(f"{'='*55}")

    # ------------------------------------------------------------------
    # Phase 1: Frame extraction
    # ------------------------------------------------------------------
    print("\n[Phase 1] Extracting frames...")
    frames, video_fps = extract_frames(
        video_path,
        sample_fps=sample_fps,
        max_frames=max_frames,
    )

    if not frames:
        raise ValueError("No frames could be extracted from the video.")

    # ------------------------------------------------------------------
    # Phase 2: Frame-level detection
    # ------------------------------------------------------------------
    print("\n[Phase 2] Running deepfake detection on frames...")
    detection_results = predict_batch(frames)

    raw_scores = [r["score"] for r in detection_results]
    print("[detector] Face detection disabled; using full-frame analysis.")

    # ------------------------------------------------------------------
    # Phase 3: Temporal localization
    # ------------------------------------------------------------------
    print("\n[Phase 3] Temporal localization...")
    smooth = smooth_scores(raw_scores)
    labels = classify_scores(smooth)
    segments = get_segments(labels)

    # ------------------------------------------------------------------
    # Phase 4: Fragility scoring
    # ------------------------------------------------------------------
    if run_fragility:
        print("\n[Phase 4] Computing adversarial fragility scores...")
        fragility_scores = compute_fragility(frames, sample_every=3)
    else:
        print("\n[Phase 4] Fragility scoring skipped.")
        fragility_scores = [0.0] * len(frames)
    avg_fragility = float(np.mean(fragility_scores))

    # ------------------------------------------------------------------
    # Phase 5: Timeline plot
    # ------------------------------------------------------------------
    print("\n[Phase 5] Generating timeline plot...")
    timeline_path = plot_timeline(
        scores=smooth,
        labels=labels,
        sample_fps=sample_fps,
        fragility_scores=fragility_scores if run_fragility else None,
    )

    # ------------------------------------------------------------------
    # Phase 6: Grad-CAM heatmaps
    # ------------------------------------------------------------------
    heatmap_paths = {}
    heatmap_evidence = []
    if run_gradcam:
        print("\n[Phase 6] Generating Grad-CAM heatmaps for fake segments...")
        heatmap_paths = generate_segment_gradcams(
            frames=frames,
            scores=smooth,
            segments=segments,
            sample_fps=sample_fps,
        )
        heatmap_evidence = generate_top_evidence_gradcams(
            frames=frames,
            scores=smooth,
            sample_fps=sample_fps,
            top_n=5,
        )

    # ------------------------------------------------------------------
    # Phase 7: Context verification (OCR + audio text)
    # ------------------------------------------------------------------
    print("\n[Phase 7] Context verification...")
    context_sim, context_flag, audio_text, sync_score, sync_details = check_context(
        video_path,
        claim_text,
        include_sync_details=True,
    )

    # ------------------------------------------------------------------
    # Phase 8: Segment report
    # ------------------------------------------------------------------
    avg_score = float(np.mean(raw_scores))
    reliability = get_reliability(avg_fragility)
    if max(raw_scores) > 0.75:
        verdict = "Manipulated"
    elif context_flag:
        verdict = "Misleading Context"
    elif avg_score < 0.4:
        verdict = "Authentic"
    else:
        verdict = "Uncertain"

    segment_reports = []
    for label, start, end in segments:
        seg_scores = smooth[start:end + 1]
        seg_frag = fragility_scores[start:end + 1]
        avg_seg_score = float(np.mean(seg_scores))
        avg_seg_frag = float(np.mean(seg_frag))

        start_time = round(start / sample_fps, 2)
        end_time = round(end / sample_fps, 2)
        duration = round(end_time - start_time, 2)

        segment_reports.append({
            "label":       label,
            "start_sec":   start_time,
            "end_sec":     end_time,
            "duration_sec": duration,
            "avg_score":   round(avg_seg_score, 4),
            "intensity":   get_intensity(avg_seg_score),
            "reliability": get_reliability(avg_seg_frag),
            "fragility":   round(avg_seg_frag, 6),
        })

    # ------------------------------------------------------------------
    # Console output
    # ------------------------------------------------------------------
    print(f"\n{'='*55}")
    print("  TEMPORAL ANALYSIS RESULTS")
    print(f"{'='*55}")
    for seg in segment_reports:
        print(f"""
  Segment:     {seg['start_sec']}s → {seg['end_sec']}s ({seg['duration_sec']}s)
  Label:       {seg['label']}
  Intensity:   {seg['intensity']}
  Avg Score:   {seg['avg_score']:.3f}
  Reliability: {seg['reliability']}  (fragility={seg['fragility']:.5f})""")

    print(f"\n{'='*55}")
    print("  FINAL VERDICT")
    print(f"{'='*55}")
    print(f"  Overall Fake Score:  {avg_score:.3f}")
    print(f"  Avg Fragility:       {avg_fragility:.5f}")
    print(f"  Context Similarity:  {context_sim:.3f}")
    print(f"  Context Flag:        {context_flag}")
    print(f"  Sync Score:          {sync_score:.3f}")
    print(f"  Verdict:             {verdict}")
    print("  Visual Source:        Full frame")
    print(f"  Timeline:            {timeline_path}")
    if heatmap_paths:
        for k, v in heatmap_paths.items():
            print(f"  Heatmap (seg {k}):    {v}")
    print(f"{'='*55}\n")

    # ------------------------------------------------------------------
    # Return structured result for Person 2
    # ------------------------------------------------------------------
    result = {
        # Summary scores (Person 2's fusion layer consumes these)
        "avg_score":            avg_score,
        "p_fake":               avg_score,
        "avg_fragility":        avg_fragility,
        "fragility":            avg_fragility,
        "fragility_enabled":    run_fragility,
        "context_sim":          context_sim,
        "context_flag":         context_flag,
        "audio_text":           audio_text,
        "sync_score":           sync_score,
        "sync_details":         sync_details,
        "visual_source":        "full_frame",
        "verdict":              verdict,
        "reliability":          reliability,
        "file_hash":            get_file_hash(video_path),

        # Per-frame arrays (for UI rendering)
        "frames":               frames,
        "raw_scores":           raw_scores,
        "smooth_scores":        smooth,
        "fragility_scores":     fragility_scores,
        "labels":               labels,

        # Segments
        "segments":             segment_reports,

        # Output file paths
        "timeline_path":        timeline_path,
        "heatmap_paths":        heatmap_paths,
        "heatmap_evidence":     heatmap_evidence,

        # Metadata
        "num_frames":           len(frames),
        "sample_fps":           sample_fps,
        "video_fps":            video_fps,
    }
    result["explanation"] = generate_explanation(result)

    # Save result JSON for Person 2 to pick up
    json_path = os.path.join(OUTPUT_DIR, "analysis_result.json")
    with open(json_path, "w") as f:
        # fragility_scores is long — store summary only in JSON
        json_result = {k: v for k, v in result.items()
                       if k not in ("frames", "raw_scores", "smooth_scores",
                                    "fragility_scores", "labels")}
        json.dump(json_result, f, indent=2)
    print(f"[core] Result saved → {json_path}")

    return result


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    video = sys.argv[1] if len(sys.argv) > 1 else "sample.mp4"
    analyze_video(video)
