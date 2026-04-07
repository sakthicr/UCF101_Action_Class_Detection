"""
Frame Extraction Module
========================
Extracts and samples frames from video files for both
classification and anomaly detection pipelines.

Strategy:
  - Classification: Uniform temporal sampling (SEQ_LENGTH frames)
  - Anomaly Detection: Sequential extraction up to MAX_FRAMES
"""

import cv2
import numpy as np


def extract_frames_for_classification(
    video_path: str,
    seq_length: int = 10,
    img_size: int = 224,
) -> np.ndarray:
    """
    Extract `seq_length` uniformly-spaced frames from `video_path`.

    Each frame is resized to (img_size, img_size) and returned as
    a uint8 RGB array of shape (seq_length, img_size, img_size, 3).
    """
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(total_frames // seq_length, 1)

    frames = []
    for i in range(seq_length):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i * step)
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (img_size, img_size))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)

    cap.release()

    # Pad if insufficient frames
    while len(frames) < seq_length:
        frames.append(frames[-1] if frames else np.zeros((img_size, img_size, 3), dtype=np.uint8))

    return np.array(frames, dtype=np.uint8)


def extract_frames_for_anomaly(
    video_path: str,
    img_size: int = 64,
    max_frames: int = 30,
) -> np.ndarray:
    """
    Extract up to `max_frames` sequential frames for the anomaly
    detection autoencoder.  Frames are normalised to [0, 1].
    """
    cap = cv2.VideoCapture(video_path)
    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (img_size, img_size))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame / 255.0)
        if len(frames) >= max_frames:
            break

    cap.release()
    return np.array(frames, dtype=np.float32)
