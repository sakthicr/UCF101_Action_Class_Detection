"""
Configuration constants for the deployment pipeline.

All hyper-parameters and paths are centralised here so that
the application code stays clean and reproducible.
"""

# ── Application metadata ────────────────────────────────────────────────
APP_TITLE = "UCF-101 Action Classification & Anomaly Detection"
APP_DESCRIPTION = (
    "Multi-model deep learning system integrating supervised classification "
    "(Xception + BiLSTM + Attention) with unsupervised anomaly detection "
    "(CNN Autoencoder) for real-time video analysis."
)

# ── Classification pipeline ─────────────────────────────────────────────
CLASS_NAMES = [
    "ApplyEyeMakeup",
    "Archery",
    "BasketballDunk",
    "BenchPress",
    "Biking",
]

SEQ_LENGTH       = 10          # Number of frames sampled per video
CLASSIFICATION_IMG_SIZE = 224  # Xception input resolution

# ── Anomaly detection pipeline ──────────────────────────────────────────
ANOMALY_IMG_SIZE  = 64         # Autoencoder input resolution
LATENT_DIM        = 100        # Autoencoder latent dimension
ANOMALY_THRESHOLD = 0.0509     # Target reconstruction-error threshold from threshold.npy

# ── Model paths (relative to deployment/) ───────────────────────────────
CNN_MODEL_PATH            = "models/cnn_model.keras"
LSTM_MODEL_PATH           = "models/lstm_model.keras"
ANOMALY_MODEL_PATH        = "models/autoencoder.keras"

# ── Confidence calibration ──────────────────────────────────────────────
TEMPERATURE = 1.5              # Temperature scaling factor for softmax
