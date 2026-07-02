"""
video_processor.py — Full end-to-end video anomaly detection pipeline.

Flow:
  1. Decode all frames from input video (original resolution kept for output)
  2. Preprocess frames → grayscale 128×128 + CLAHE
  3. Compute Farneback optical flow between consecutive frames
  4. Build overlapping 5-frame clips (raw + flow channels)
  5. Run each clip through MNAD model (with AMP on CUDA)
  6. Accumulate per-frame anomaly scores (average over overlapping clips)
  7. Threshold with Min-Max normalization (normalized_score > 0.5)
  8. Re-encode output video: anomalous frames get red circles via draw_anomaly_circles
  9. Return list of anomaly timestamps as ["MM:SS", ...]
"""

import gc
import logging
import math
import os
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch

from ml_model import (
    CLIP_LEN,
    IMG_SIZE,
    MNAD,
    compute_flow_mag,
    load_model,
    preprocess_frame,
    score_clip,
)

logger = logging.getLogger(__name__)


def draw_anomaly_circles(
    original_frame_bgr: np.ndarray,
    preprocessed_gray:  np.ndarray,
    recon_gray:         np.ndarray,
    min_area:  int   = 150,
) -> np.ndarray:
    """
    Draw ONE red circle around the absolute largest anomalous region.
    """
    h_orig, w_orig = original_frame_bgr.shape[:2]

    # Handle mismatched types between uint8 (preprocessed) and float32 (recon)
    if preprocessed_gray.dtype != recon_gray.dtype:
        preprocessed_gray = preprocessed_gray.astype(np.float32)
        recon_gray = recon_gray.astype(np.float32)

    # 1. Calculate absolute diff (values are in [0, 1] range)
    diff = cv2.absdiff(preprocessed_gray, recon_gray)
    
    # 2. Scale to 0-255 ABSOLUTELY. 
    # CRITICAL FIX: Do NOT use NORM_MINMAX, because it stretches faint background noise to 255.
    diff_8u = np.clip(diff * 255.0, 0, 255).astype(np.uint8)
    
    # 3. Hard suppress low-level background noise.
    # Anomaly differences are usually sharp. Background noise is faint.
    _, diff_cleaned = cv2.threshold(diff_8u, 30, 255, cv2.THRESH_TOZERO)
    
    # 4. Apply a HEAVY blur to merge the anomaly body
    blurred = cv2.GaussianBlur(diff_cleaned, (35, 35), 0)
    
    # 5. Otsu's thresholding
    if blurred.max() > 0:
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        binary = np.zeros_like(blurred)
    
    # 6. Apply Morphological operations to clean up dots
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel) # Removes small noise
    binary = cv2.morphologyEx(binary, cv2.MORPH_DILATE, kernel) # Thickens the main blob
    
    # 7. Find contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    annotated = original_frame_bgr.copy()
    
    # 8. THE HIGHLANDER RULE (Only one circle)
    if contours:
        largest_cnt = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest_cnt) > 200: # Slightly increased area threshold
            (cx, cy), radius = cv2.minEnclosingCircle(largest_cnt)
            
            scale_x = w_orig / IMG_SIZE
            scale_y = h_orig / IMG_SIZE
            
            cx_s = int(cx * scale_x)
            cy_s = int(cy * scale_y)
            r_s  = int(radius * max(scale_x, scale_y))
            r_s  = max(r_s, 12)
            
            cv2.circle(annotated, (cx_s, cy_s), r_s, (0, 0, 255), 2)
            
    return annotated


def _format_timestamp(frame_idx: int, fps: float) -> str:
    total_secs = frame_idx / max(fps, 1e-6)
    mm = int(total_secs // 60)
    ss = int(total_secs % 60)
    return f"{mm:02d}:{ss:02d}"


def process_video(
    input_path:      str,
    output_path:     str,
    weights_path:    str,
    progress_cb:     Callable[[str], None] | None = None,
) -> list[str]:
    """
    Process a video file through the MNAD v3 anomaly detection pipeline.

    Args:
        input_path    : Path to the input video file (.mp4 / .avi / .mov)
        output_path   : Path to write the annotated output video
        weights_path  : Path to the MNAD weights file (.pth)
        progress_cb   : Optional callback(message: str) for status updates

    Returns:
        List of unique anomaly timestamps in "MM:SS" format
    """
    def _cb(msg: str):
        logger.info(msg)
        if progress_cb:
            progress_cb(msg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _cb(f"🖥️  Using device: {device}")

    # ── 1. Load model ──────────────────────────────────────────────────────────
    _cb("⚙️  Loading MNAD v3 model...")
    model: MNAD = load_model(weights_path, device)

    # ── 2. Read all frames ────────────────────────────────────────────────────
    _cb("📹 Reading video frames...")
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")

    fps        = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames_bgr:  list[np.ndarray] = []
    frames_gray: list[np.ndarray] = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames_bgr.append(frame)
        frames_gray.append(preprocess_frame(frame, IMG_SIZE))

    cap.release()
    n_frames = len(frames_gray)
    _cb(f"   {n_frames} frames decoded  ({n_frames / fps:.1f}s @ {fps:.1f} fps)")

    if n_frames < CLIP_LEN:
        raise ValueError(
            f"Video is too short ({n_frames} frames). Minimum is {CLIP_LEN} frames."
        )

    # ── 3. Compute optical flow ───────────────────────────────────────────────
    _cb("🌊 Computing Farneback optical flow...")
    flows: list[np.ndarray] = []
    for i in range(n_frames - 1):
        flows.append(compute_flow_mag(frames_gray[i], frames_gray[i + 1]))
    # Last frame: duplicate the second-to-last flow
    flows.append(flows[-1].copy() if flows else np.zeros((IMG_SIZE, IMG_SIZE), np.float32))

    # ── 4 & 5. Clip-level inference ───────────────────────────────────────────
    _cb("🧠 Running MNAD inference (clip-by-clip)...")

    score_acc = np.zeros(n_frames, dtype=np.float64)
    count_acc = np.zeros(n_frames, dtype=np.float64)
    # Store per-frame accumulated reconstruction (raw channels only)
    recon_acc = np.zeros((n_frames, IMG_SIZE, IMG_SIZE), dtype=np.float64)

    n_clips   = n_frames - CLIP_LEN + 1
    log_every = max(1, n_clips // 10)

    for s in range(n_clips):
        raw  = np.stack(frames_gray[s : s + CLIP_LEN])    # (CLIP_LEN, H, W)
        flow = np.stack(flows[s : s + CLIP_LEN])           # (CLIP_LEN, H, W)
        clip = np.concatenate([raw, flow], axis=0).astype(np.float32)  # (2*CLIP_LEN,H,W)

        clip_score, recon_raw = score_clip(clip, model, device)  # (CLIP_LEN, H, W)

        for t in range(CLIP_LEN):
            fi = s + t
            score_acc[fi] += clip_score
            count_acc[fi] += 1
            recon_acc[fi] += recon_raw[t]

        if s % log_every == 0:
            _cb(f"   Clip {s + 1}/{n_clips} processed...")

    # Average over overlapping clips
    count_acc  = np.maximum(count_acc, 1.0)
    frame_scores = (score_acc / count_acc).astype(np.float32)
    frame_recons = (recon_acc / count_acc[:, None, None]).astype(np.float32)

    # ── 6. Detect anomalous frames ────────────────────────────────────────────
    _cb("📊 Computing anomaly thresholds...")
    score_min = float(frame_scores.min())
    score_max = float(frame_scores.max())
    
    if score_max > score_min:
        normalized_scores = (frame_scores - score_min) / (score_max - score_min)
    else:
        normalized_scores = np.zeros_like(frame_scores)
        
    ANOMALY_THRESHOLD = 0.5
    _cb(f"   Score min={score_min:.5f}  max={score_max:.5f}  threshold={ANOMALY_THRESHOLD}")

    anomaly_mask = normalized_scores > ANOMALY_THRESHOLD
    n_anomaly    = int(anomaly_mask.sum())
    _cb(f"   Anomalous frames: {n_anomaly}/{n_frames} ({100*n_anomaly/n_frames:.1f}%)")

    # Free GPU memory before writing output
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    # ── 7. Write annotated output video ──────────────────────────────────────
    _cb("🎬 Encoding annotated output video...")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Use VP8 for webm support in HTML5
    fourcc = cv2.VideoWriter_fourcc(*"VP80")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*"vp09")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    anomaly_timestamps: list[str] = []
    seen_ts: set[str] = set()

    for fi, (frame_bgr, is_anomaly) in enumerate(zip(frames_bgr, anomaly_mask)):
        if is_anomaly:
            annotated = draw_anomaly_circles(
                frame_bgr,
                frames_gray[fi],
                frame_recons[fi],
            )
            # Record unique timestamp
            ts = _format_timestamp(fi, fps)
            if ts not in seen_ts:
                seen_ts.add(ts)
                anomaly_timestamps.append(ts)
        else:
            annotated = frame_bgr

        writer.write(annotated)

    writer.release()
    _cb(f"✅ Output video written: {output_path}")
    _cb(f"   Anomaly timestamps ({len(anomaly_timestamps)}): {anomaly_timestamps[:10]}...")

    # Sort timestamps
    anomaly_timestamps.sort()

    return anomaly_timestamps
