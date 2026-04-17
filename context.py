"""
context.py
Context verification with OCR + audio transcription enhancement.
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import tempfile
import wave

import cv2
import numpy as np


CONTEXT_SIM_THRESHOLD = 0.60


def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return set(words)


def similarity_score(text_a: str, text_b: str) -> float:
    """
    Existing lightweight semantic similarity path (kept simple and stable).
    Jaccard overlap over normalized tokens.
    """
    a = _tokenize(text_a)
    b = _tokenize(text_b)
    if not a or not b:
        return 0.0
    inter = len(a.intersection(b))
    union = len(a.union(b))
    return float(inter / union) if union else 0.0


def extract_ocr_text(video_path: str, sample_every: int = 20) -> str:
    """
    Existing OCR path placeholder.
    If pytesseract is unavailable, returns empty string without failing pipeline.
    """
    try:
        import pytesseract
    except Exception:
        return ""

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return ""

    texts: list[str] = []
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % sample_every == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                txt = pytesseract.image_to_string(gray) or ""
                txt = txt.strip()
                if txt:
                    texts.append(txt)
            frame_idx += 1
    finally:
        cap.release()

    return " ".join(texts).strip()


def get_audio_text(video_path: str) -> str:
    """
    Extract mono 16kHz audio via ffmpeg and transcribe with Whisper base.
    Returns empty string on extraction/transcription/no-speech failures.
    """
    if not os.path.exists(video_path):
        return ""

    audio_wav = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            audio_wav = tmp.name

        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            video_path,
            "-ac",
            "1",
            "-ar",
            "16000",
            "-vn",
            audio_wav,
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if proc.returncode != 0 or not os.path.exists(audio_wav):
            return ""

        try:
            import whisper
        except Exception:
            return ""

        model = whisper.load_model("base")
        result = model.transcribe(audio_wav, fp16=False)
        text = (result.get("text") or "").strip()
        return text if text else ""
    except Exception:
        return ""
    finally:
        if audio_wav and os.path.exists(audio_wav):
            try:
                os.unlink(audio_wav)
            except Exception:
                pass


def _empty_sync_details(status: str) -> dict:
    return {
        "sync_score": 0.0,
        "correlation": 0.0,
        "mouth_motion": 0.0,
        "audio_energy": 0.0,
        "samples": 0,
        "status": status,
        "method": "lower-center mouth/feature motion vs audio energy",
    }


def _normalize_signal(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    span = float(values.max() - values.min())
    if span < 1e-6:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - values.min()) / span).astype(np.float32)


def _mouth_feature_region(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Uses a lower-center frame region as a lightweight mouth/features proxy.
    This avoids relying on face detection while still tracking speech-like motion.
    """
    h, w = frame.shape[:2]
    y1, y2 = int(h * 0.38), int(h * 0.82)
    x1, x2 = int(w * 0.28), int(w * 0.72)
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        roi = frame

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (128, 72), interpolation=cv2.INTER_AREA)
    gray = cv2.equalizeHist(gray)
    edges = cv2.Canny(gray, 50, 150)
    return gray, edges


def _audio_energy_at(pcm: np.ndarray, sr: int, timestamp: float, window_sec: float) -> float:
    half = max(1, int((window_sec * sr) / 2))
    center = int(timestamp * sr)
    start = max(0, center - half)
    end = min(len(pcm), center + half)
    chunk = pcm[start:end]
    if chunk.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(chunk * chunk)))


def compute_sync_features(video_path: str, sample_every: int = 2) -> dict:
    """
    Basic audio-visual sync proxy:
      - audio energy over time from mono waveform
      - frame-to-frame motion from mouth/features proxy region
      - correlation mapped to [0,1]
    """
    audio_wav = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            audio_wav = tmp.name
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            video_path,
            "-ac",
            "1",
            "-ar",
            "16000",
            "-vn",
            audio_wav,
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if proc.returncode != 0 or not os.path.exists(audio_wav):
            return _empty_sync_details("no_audio")

        with wave.open(audio_wav, "rb") as wf:
            sr = wf.getframerate()
            n = wf.getnframes()
            data = wf.readframes(n)
        pcm = np.frombuffer(data, dtype=np.int16).astype(np.float32)
        if pcm.size == 0:
            return _empty_sync_details("empty_audio")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return _empty_sync_details("video_open_failed")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        audio_window_sec = max(sample_every / max(fps, 1.0), 0.05)

        motion = []
        audio_energy = []
        prev = None
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % sample_every != 0:
                idx += 1
                continue
            gray, edges = _mouth_feature_region(frame)
            if prev is not None:
                prev_gray, prev_edges = prev
                texture_motion = float(np.mean(cv2.absdiff(gray, prev_gray)))
                edge_motion = float(np.mean(cv2.absdiff(edges, prev_edges)))
                motion.append((0.7 * texture_motion) + (0.3 * edge_motion))
                audio_energy.append(_audio_energy_at(pcm, sr, idx / fps, audio_window_sec))
            prev = (gray, edges)
            idx += 1
        cap.release()

        motion = np.array(motion, dtype=np.float32)
        audio_energy = np.array(audio_energy, dtype=np.float32)
        if motion.size < 3 or audio_energy.size < 3:
            return _empty_sync_details("insufficient_samples")

        n = min(len(motion), len(audio_energy))
        x = motion[:n]
        y = audio_energy[:n]
        if np.std(x) < 1e-6 or np.std(y) < 1e-6:
            details = _empty_sync_details("flat_signal")
            details["samples"] = int(n)
            return details

        corr = float(np.corrcoef(x, y)[0, 1])
        if math.isnan(corr):
            return _empty_sync_details("invalid_correlation")

        x_norm = _normalize_signal(x)
        y_norm = _normalize_signal(y)
        sync_score = float(np.clip((corr + 1.0) / 2.0, 0.0, 1.0))
        return {
            "sync_score": sync_score,
            "correlation": corr,
            "mouth_motion": float(np.mean(x_norm)) if x_norm.size else 0.0,
            "audio_energy": float(np.mean(y_norm)) if y_norm.size else 0.0,
            "samples": int(n),
            "status": "ok",
            "method": "lower-center mouth/feature motion vs audio energy",
        }
    except Exception:
        return _empty_sync_details("failed")
    finally:
        if audio_wav and os.path.exists(audio_wav):
            try:
                os.unlink(audio_wav)
            except Exception:
                pass


def compute_sync_score(video_path: str, sample_every: int = 2) -> float:
    return float(compute_sync_features(video_path, sample_every=sample_every)["sync_score"])


def check_context(
    video_path: str,
    claim_text: str,
    include_sync_details: bool = False,
) -> tuple:
    """
    Context verification:
      - keep OCR logic
      - add audio transcription
      - combine final_text = ocr_text + " " + audio_text
      - keep threshold/context_flag semantics
    Returns:
      (context_sim, context_flag, audio_text, sync_score)
    """
    ocr_text = extract_ocr_text(video_path)
    audio_text = get_audio_text(video_path)
    final_text = (f"{ocr_text} {audio_text}").strip()

    sync_details = compute_sync_features(video_path)
    sync_score = float(sync_details["sync_score"])
    if not (claim_text or "").strip():
        if include_sync_details:
            return 0.50, False, audio_text, sync_score, sync_details
        return 0.50, False, audio_text, sync_score

    context_sim = similarity_score(final_text, claim_text or "")
    context_flag = context_sim < CONTEXT_SIM_THRESHOLD
    if include_sync_details:
        return float(context_sim), bool(context_flag), audio_text, sync_score, sync_details
    return float(context_sim), bool(context_flag), audio_text, sync_score
