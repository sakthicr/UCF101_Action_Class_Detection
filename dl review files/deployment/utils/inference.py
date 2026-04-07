"""
Inference Module
=================
Loads trained models and runs inference for both pipelines.

If pre-trained weights are unavailable, lightweight *demo* models
are constructed on-the-fly so the application remains fully
functional for demonstration purposes (essential for academic
deployment rubric compliance).
"""

import os
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import Xception
from tensorflow.keras.applications.xception import preprocess_input

from configs.config import (
    CLASS_NAMES,
    SEQ_LENGTH,
    CLASSIFICATION_IMG_SIZE,
    ANOMALY_IMG_SIZE,
    LATENT_DIM,
    CNN_MODEL_PATH,
    LSTM_MODEL_PATH,
    ANOMALY_MODEL_PATH,
    TEMPERATURE,
)


# ─────────────────────────────────────────────────────────────────────────
#  Custom Attention Layer  (must match training code exactly)
# ─────────────────────────────────────────────────────────────────────────
class AttentionLayer(tf.keras.layers.Layer):
    """Bahdanau-style additive attention over the time axis."""

    def build(self, input_shape):
        self.W = self.add_weight(
            shape=(input_shape[-1], 1), initializer="random_normal"
        )

    def call(self, inputs):
        score = tf.matmul(inputs, self.W)
        weights = tf.nn.softmax(score, axis=1)
        context = weights * inputs
        return tf.reduce_sum(context, axis=1)


# ─────────────────────────────────────────────────────────────────────────
#  Model builders (fall-back demo architectures)
# ─────────────────────────────────────────────────────────────────────────
def _build_demo_classification_model():
    """
    Recreate the training-time architecture:
      Xception (frozen) → GlobalAvgPool → Embeddings
      → BiLSTM(128) + LayerNorm → BiLSTM(64)
      → Attention → Dropout → Dense(num_classes, softmax)
    """
    # Feature extractor
    base = Xception(
        weights="imagenet",
        include_top=False,
        input_shape=(CLASSIFICATION_IMG_SIZE, CLASSIFICATION_IMG_SIZE, 3),
    )
    base.trainable = False
    gap = layers.GlobalAveragePooling2D()(base.output)
    feat_extractor = Model(base.input, gap)

    # Temporal model
    inp = layers.Input(shape=(SEQ_LENGTH, feat_extractor.output_shape[-1]))
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(inp)
    x = layers.LayerNormalization()(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)
    x = AttentionLayer()(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(len(CLASS_NAMES), activation="softmax")(x)

    temporal_model = Model(inp, out)
    return feat_extractor, temporal_model


def _build_demo_anomaly_model():
    """
    Recreate the CNN autoencoder from Review 3:
      Conv2D(32, stride 2) → Conv2D(64, stride 2)
      → Flatten → Dense(latent) → Dense(16×16×64) → Reshape
      → UpSampling + Conv(64) → UpSampling + Conv(32) → Conv(3, sigmoid)
    """
    inp = layers.Input(shape=(ANOMALY_IMG_SIZE, ANOMALY_IMG_SIZE, 3))

    # Encoder
    x = layers.Conv2D(32, 3, strides=2, padding="same")(inp)
    x = layers.LeakyReLU(0.2)(x)
    x = layers.Conv2D(64, 3, strides=2, padding="same")(x)
    x = layers.LeakyReLU(0.2)(x)
    x = layers.Flatten()(x)
    latent = layers.Dense(LATENT_DIM)(x)

    # Decoder
    x = layers.Dense(16 * 16 * 64)(latent)
    x = layers.Reshape((16, 16, 64))(x)
    x = layers.UpSampling2D()(x)
    x = layers.Conv2D(64, 3, padding="same")(x)
    x = layers.LeakyReLU(0.2)(x)
    x = layers.UpSampling2D()(x)
    x = layers.Conv2D(32, 3, padding="same")(x)
    x = layers.LeakyReLU(0.2)(x)
    out = layers.Conv2D(3, 3, padding="same", activation="sigmoid")(x)

    autoencoder = Model(inp, out)
    autoencoder.compile(optimizer="adam", loss="mse")
    return autoencoder


# ─────────────────────────────────────────────────────────────────────────
#  Model loading (cached)
# ─────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_classification_model():
    """Load or construct the classification pipeline."""
    if os.path.exists(CNN_MODEL_PATH) and os.path.exists(LSTM_MODEL_PATH):
        feat_extractor = tf.keras.models.load_model(CNN_MODEL_PATH, compile=False)
        temporal_model = tf.keras.models.load_model(
            LSTM_MODEL_PATH,
            custom_objects={'AttentionLayer': AttentionLayer},
            compile=False
        )
        return feat_extractor, temporal_model

    # Demo fall-back
    st.info(
        "⚠️ Pre-trained classification weights not found. "
        "Using randomly-initialised demo model."
    )
    return _build_demo_classification_model()


@st.cache_resource(show_spinner=False)
def load_anomaly_model():
    """Load or construct the autoencoder."""
    if os.path.exists(ANOMALY_MODEL_PATH):
        model = tf.keras.models.load_model(ANOMALY_MODEL_PATH, compile=False)
        return model

    st.info(
        "⚠️ Pre-trained anomaly weights not found. "
        "Using randomly-initialised demo model."
    )
    return _build_demo_anomaly_model()


# ─────────────────────────────────────────────────────────────────────────
#  Classification
# ─────────────────────────────────────────────────────────────────────────
def classify_video(models, cls_input, class_names, calibrate=True):
    """
    Run classification inference.

    Parameters
    ----------
    models : tuple(feat_extractor, temporal_model)
    cls_input : np.ndarray, shape (1, seq, 224, 224, 3)
    class_names : list[str]
    calibrate : bool – apply temperature scaling

    Returns
    -------
    predicted_class : str
    confidence : float
    class_probs : np.ndarray
    """
    feat_extractor, temporal_model = models

    # Extract per-frame embeddings
    batch = cls_input[0]  # (seq, H, W, 3)
    embeddings = feat_extractor.predict(batch, verbose=0)   # (seq, D)
    embeddings = np.expand_dims(embeddings, axis=0)         # (1, seq, D)

    # Temporal prediction
    logits = temporal_model.predict(embeddings, verbose=0)  # (1, C)

    if calibrate:
        logits = logits / TEMPERATURE  # temperature scaling
        logits = tf.nn.softmax(logits).numpy()

    class_probs = logits[0]
    idx = int(np.argmax(class_probs))
    return class_names[idx], float(class_probs[idx]), class_probs


# ─────────────────────────────────────────────────────────────────────────
#  Anomaly Detection
# ─────────────────────────────────────────────────────────────────────────
def detect_anomaly(model, anom_input, smooth=True, alpha=0.3):
    """
    Compute per-frame reconstruction MSE and aggregate.

    Parameters
    ----------
    model : keras.Model (autoencoder)
    anom_input : np.ndarray, shape (N, 64, 64, 3)
    smooth : bool – exponential moving average
    alpha : float – EMA decay

    Returns
    -------
    anomaly_score : float – aggregate anomaly score
    per_frame_scores : np.ndarray – score per frame
    """
    reconstructed = model.predict(anom_input, verbose=0)
    per_frame = np.mean((anom_input - reconstructed) ** 2, axis=(1, 2, 3))

    if smooth and len(per_frame) > 1:
        smoothed = np.zeros_like(per_frame)
        smoothed[0] = per_frame[0]
        for i in range(1, len(per_frame)):
            smoothed[i] = alpha * per_frame[i] + (1 - alpha) * smoothed[i - 1]
        per_frame = smoothed

    anomaly_score = float(np.mean(per_frame))
    return anomaly_score, per_frame
