"""
utils/timeline.py
Converts raw per-frame scores into a smoothed temporal signal,
classifies frames, groups them into segments, and plots the timeline.
Person 1 owns this file.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe for server/Streamlit
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
from typing import List, Tuple

OUTPUT_DIR = "outputs"

# Thresholds
FAKE_THRESHOLD = 0.55       # above this → FAKE
REAL_THRESHOLD = 0.40       # below this → REAL
# Between 0.40 and 0.55 → UNCERTAIN

SMOOTH_WINDOW = 5           # moving average window (frames)


# ---------------------------------------------------------------------------
# Core signal processing
# ---------------------------------------------------------------------------

def smooth_scores(scores: List[float], window: int = SMOOTH_WINDOW) -> List[float]:
    """
    Applies a centred moving average to reduce per-frame noise.
    Edge frames use smaller windows (no padding artifacts).
    """
    scores = np.array(scores, dtype=np.float32)
    n = len(scores)
    smoothed = np.zeros(n)
    for i in range(n):
        lo = max(0, i - window // 2)
        hi = min(n, i + window // 2 + 1)
        smoothed[i] = np.mean(scores[lo:hi])
    return smoothed.tolist()


def classify_scores(scores: List[float]) -> List[str]:
    """
    Maps each smoothed score to a label: FAKE / UNCERTAIN / REAL.
    """
    labels = []
    for s in scores:
        if s >= FAKE_THRESHOLD:
            labels.append("FAKE")
        elif s <= REAL_THRESHOLD:
            labels.append("REAL")
        else:
            labels.append("UNCERTAIN")
    return labels


def get_segments(labels: List[str]) -> List[Tuple[str, int, int]]:
    """
    Runs length encoding on frame labels to produce contiguous segments.

    Returns list of (label, start_frame_idx, end_frame_idx).
    Merges UNCERTAIN frames into adjacent FAKE segments if sandwiched.
    """
    if not labels:
        return []

    # Raw RLE
    segments = []
    current_label = labels[0]
    start = 0
    for i in range(1, len(labels)):
        if labels[i] != current_label:
            segments.append((current_label, start, i - 1))
            current_label = labels[i]
            start = i
    segments.append((current_label, start, len(labels) - 1))

    # Merge: UNCERTAIN sandwiched between two FAKE → treat as FAKE
    merged = []
    for i, seg in enumerate(segments):
        label, s, e = seg
        if label == "UNCERTAIN":
            prev_fake = (i > 0 and segments[i - 1][0] == "FAKE")
            next_fake = (i < len(segments) - 1 and segments[i + 1][0] == "FAKE")
            if prev_fake and next_fake:
                label = "FAKE"
        merged.append((label, s, e))

    # Re-merge consecutive same-label segments after UNCERTAIN resolution
    final = []
    for seg in merged:
        if final and final[-1][0] == seg[0]:
            final[-1] = (final[-1][0], final[-1][1], seg[2])
        else:
            final.append(list(seg))

    return [tuple(s) for s in final]


# ---------------------------------------------------------------------------
# Timeline visualisation
# ---------------------------------------------------------------------------

LABEL_COLORS = {
    "FAKE":      "#EF4444",
    "UNCERTAIN": "#F59E0B",
    "REAL":      "#22C55E",
}


def plot_timeline(
    scores: List[float],
    labels: List[str],
    sample_fps: int = 5,
    save_path: str = None,
    fragility_scores: List[float] = None,
) -> str:
    """
    Generates the temporal manipulation map — the main visual output of MultiGuard-X.

    Two-panel figure:
      Top:    Smoothed fake probability curve, coloured by label.
      Bottom: Per-frame fragility (if provided), else a flat 0 line.

    Args:
        scores:           Smoothed per-frame fake scores.
        labels:           Per-frame labels (FAKE / UNCERTAIN / REAL).
        sample_fps:       FPS used for x-axis timestamps.
        save_path:        Output PNG path (defaults to outputs/timeline.png).
        fragility_scores: Optional per-frame fragility values for bottom panel.

    Returns:
        Saved file path.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if save_path is None:
        save_path = os.path.join(OUTPUT_DIR, "timeline.png")

    scores = np.array(scores)
    n = len(scores)
    times = np.array([i / sample_fps for i in range(n)])

    fig, axes = plt.subplots(
        2, 1,
        figsize=(14, 6),
        gridspec_kw={"height_ratios": [3, 1]},
        facecolor="#FFFFFF"
    )

    # ---- Top panel: fake probability over time ----
    ax1 = axes[0]
    ax1.set_facecolor("#FFFFFF")

    # Shade background by label
    for label, start, end in get_segments(labels):
        t_start = start / sample_fps
        t_end = (end + 1) / sample_fps
        ax1.axvspan(
            t_start, t_end,
            color=LABEL_COLORS[label],
            alpha=0.08,
            linewidth=0
        )

    # Score curve — colour each segment differently
    for i in range(n - 1):
        color = LABEL_COLORS.get(labels[i], "#888888")
        ax1.plot(
            times[i:i+2], scores[i:i+2],
            color=color, linewidth=2.0, alpha=0.9
        )

    # Threshold lines
    ax1.axhline(FAKE_THRESHOLD, color="#EF4444", linewidth=0.8,
                linestyle="--", alpha=0.6, label=f"Fake threshold ({FAKE_THRESHOLD})")
    ax1.axhline(REAL_THRESHOLD, color="#22C55E", linewidth=0.8,
                linestyle="--", alpha=0.6, label=f"Real threshold ({REAL_THRESHOLD})")

    ax1.set_ylim(0, 1)
    ax1.set_xlim(times[0], times[-1])
    ax1.set_ylabel("Fake Probability", color="#111827", fontsize=11)
    ax1.tick_params(colors="#111827")
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.spines[["left", "bottom"]].set_color("#D1D5DB")

    # Legend
    legend_patches = [
        mpatches.Patch(color=LABEL_COLORS["FAKE"],      label="FAKE"),
        mpatches.Patch(color=LABEL_COLORS["UNCERTAIN"], label="UNCERTAIN"),
        mpatches.Patch(color=LABEL_COLORS["REAL"],      label="REAL"),
    ]
    ax1.legend(handles=legend_patches, loc="upper right",
               framealpha=0.95, fontsize=9, labelcolor="#111827", facecolor="#FFFFFF", edgecolor="#E5E7EB")
    ax1.set_title("MultiGuard-X — Temporal Manipulation Map",
                  color="#111827", fontsize=13, pad=10)

    # ---- Bottom panel: fragility ----
    ax2 = axes[1]
    ax2.set_facecolor("#FFFFFF")

    if fragility_scores and len(fragility_scores) == n:
        frag = np.array(fragility_scores)
        ax2.fill_between(times, frag, color="#7F77DD", alpha=0.7)
        ax2.plot(times, frag, color="#AFA9EC", linewidth=1.2)
        ax2.set_ylabel("Fragility", color="#111827", fontsize=9)
    else:
        ax2.set_ylabel("Fragility\n(N/A)", color="#6B7280", fontsize=9)

    ax2.set_xlim(times[0], times[-1])
    ax2.set_xlabel("Time (seconds)", color="#111827", fontsize=11)
    ax2.tick_params(colors="#111827")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.spines[["left", "bottom"]].set_color("#D1D5DB")

    plt.tight_layout(pad=1.5)
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)

    print(f"[timeline] Saved → {save_path}")
    return save_path
