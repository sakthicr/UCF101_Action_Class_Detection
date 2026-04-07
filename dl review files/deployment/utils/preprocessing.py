"""
Preprocessing Module
=====================
Prepares extracted frames for each model's expected input format.

  - Classification: Xception preprocess_input → (1, SEQ_LENGTH, 2048) embeddings
  - Anomaly:        Normalisation → (N, 64, 64, 3) float32
"""

import numpy as np


def preprocess_for_classification(frames: np.ndarray) -> np.ndarray:
    """
    Apply Xception-style preprocessing to a batch of frames.

    Parameters
    ----------
    frames : np.ndarray, shape (seq_length, 224, 224, 3), dtype uint8

    Returns
    -------
    np.ndarray, shape (1, seq_length, 224, 224, 3), dtype float32
        Ready for feature extraction via the Xception base.
    """
    from tensorflow.keras.applications.xception import preprocess_input

    processed = preprocess_input(frames.astype(np.float32).copy())
    return np.expand_dims(processed, axis=0)  # add batch dim


def preprocess_for_anomaly(frames: np.ndarray) -> np.ndarray:
    """
    Anomaly frames are already normalised during extraction.
    Simply ensure shape is (N, 64, 64, 3).
    """
    return frames.astype(np.float32)
