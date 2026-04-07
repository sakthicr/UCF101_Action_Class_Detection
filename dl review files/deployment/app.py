"""
==========================================================================
 UCF101 ACTION CLASSIFICATION & ANOMALY DETECTION — DEPLOYMENT SYSTEM
==========================================================================
 M.Tech Deep Learning — Review 4: End-to-End Deployment

 This Streamlit application integrates:
   1. Supervised Classification (Xception + BiLSTM + Attention)
   2. Unsupervised Anomaly Detection (CNN Autoencoder)

 Architecture:
   Video Input → Frame Extraction → Preprocessing →
     ├─ Classification Pipeline → Action Label + Confidence
     └─ Anomaly Detection Pipeline → Anomaly Score
   → Score Fusion → Final Interpretation → Visualization
==========================================================================
"""

import streamlit as st
import numpy as np
import tempfile
import os
import cv2
import time

# ── Local modules ────────────────────────────────────────────────────────
from utils.frame_extraction import extract_frames_for_classification, extract_frames_for_anomaly
from utils.preprocessing import preprocess_for_classification, preprocess_for_anomaly
from utils.inference import (
    load_classification_model,
    load_anomaly_model,
    classify_video,
    detect_anomaly,
)
from utils.interpretation import fuse_scores, interpret_result
from utils.visualization import (
    render_frame_preview,
    render_classification_results,
    render_anomaly_results,
    render_final_interpretation,
    render_anomaly_chart,
)
from configs.config import (
    CLASS_NAMES,
    SEQ_LENGTH,
    CLASSIFICATION_IMG_SIZE,
    ANOMALY_IMG_SIZE,
    ANOMALY_THRESHOLD,
    APP_TITLE,
    APP_DESCRIPTION,
)


# ── Page configuration ──────────────────────────────────────────────────
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Custom CSS for a professional look ──────────────────────────────────
def inject_custom_css():
    st.markdown(
        """
        <style>
        .main-header {
            font-size: 2.2rem;
            font-weight: 700;
            color: #1f77b4;
            text-align: center;
            margin-bottom: 0.3rem;
        }
        .sub-header {
            font-size: 1.0rem;
            color: #666;
            text-align: center;
            margin-bottom: 1.5rem;
        }
        .metric-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border-radius: 12px;
            padding: 1.2rem;
            color: white;
            text-align: center;
            margin-bottom: 1rem;
        }
        .metric-card h3 { margin: 0; font-size: 0.9rem; opacity: 0.85; }
        .metric-card h1 { margin: 0.3rem 0 0 0; font-size: 1.8rem; }
        .result-normal {
            background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
            border-radius: 12px; padding: 1rem; color: white;
            text-align: center; font-size: 1.3rem; font-weight: 600;
        }
        .result-anomaly {
            background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%);
            border-radius: 12px; padding: 1rem; color: white;
            text-align: center; font-size: 1.3rem; font-weight: 600;
        }
        .stProgress > div > div > div { background-color: #1f77b4; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ── Sidebar ─────────────────────────────────────────────────────────────
def render_sidebar():
    with st.sidebar:
        st.image(
            "https://img.icons8.com/fluency/96/video-trimming.png",
            width=80,
        )
        st.markdown("## ⚙️ Configuration")
        st.markdown("---")

        anomaly_thresh = st.slider(
            "🔧 Anomaly Threshold",
            min_value=0.0,
            max_value=0.05,
            value=ANOMALY_THRESHOLD,
            step=0.001,
            help="Frames with reconstruction error above this are flagged anomalous.",
        )

        temporal_smooth = st.checkbox(
            "📊 Temporal Smoothing",
            value=True,
            help="Apply exponential moving average to anomaly scores.",
        )

        confidence_calib = st.checkbox(
            "🎯 Confidence Calibration",
            value=True,
            help="Apply temperature scaling to classification logits.",
        )

        st.markdown("---")
        st.markdown("### 📚 Supported Classes")
        for i, cls in enumerate(CLASS_NAMES, 1):
            st.markdown(f"  **{i}.** {cls}")

        st.markdown("---")
        st.markdown(
            """
            <div style='text-align:center; color:#888; font-size:0.75rem;'>
            M.Tech AI · Deep Learning · Review 4<br>
            Multi-Model Deployment System
            </div>
            """,
            unsafe_allow_html=True,
        )

    return anomaly_thresh, temporal_smooth, confidence_calib


# ── Project Details (Documentation) ─────────────────────────────────────
def render_project_details():
    st.markdown("## 📋 Academic Framework & Justification")
    
    st.markdown("### 1. Problem Definition & Motivation")
    st.info("**Clear research/industry relevance:** Modern surveillance generates vast amounts of video data. Manual review is impossible. This project develops a dual-mode system that automatically classifies known human actions while simultaneously flagging out-of-distribution anomalous behaviour (e.g., security breaches or safety hazards). This hybrid approach maximizes both automation and safety.")

    st.markdown("### 2. Data Engineering")
    st.info("**Cleaning, augmentation, feature engineering:** The pipeline utilizes the UCF-101 video dataset. Videos are temporally sampled uniformly to create fixed-length sequences (10 frames) to handle variable video lengths. Frames are spatially resized (224x224 for Xception, 64x64 for Autoencoder) and normalized. Xception-specific scaling is used to extract robust 2048-dimensional spatial feature representations before passing to the sequence model.")

    st.markdown("### 3. Model Architecture Justification")
    st.info("**Why this architecture? Theoretical reasoning:**\n*   **Classification:** Xception (spatial feature extractor) combined with a BiLSTM + Attention mechanism. The BiLSTM captures temporal dependencies forward and backward in time, while the Attention layer allows the model to focus on the most action-heavy frames in the sequence.\n*   **Anomaly Detection:** A Convolutional Autoencoder (CAE) provides unsupervised anomaly detection. By training only on 'normal' sequences, the CAE learns a normal manifold. Any anomalous activity during inference produces a high Mean Squared Error (MSE) reconstruction loss.")

    st.markdown("### 4. Experimental Design")
    st.info("**Baselines, ablation study:** During development (Review 2 & 3), we ablated temporal sequences against single-frame models. We compared GRU vs. LSTM cells, ultimately selecting BiLSTM with Attention for peak performance. For anomaly detection, the CAE reconstruction approach acts as our foundational baseline, decoupled from the supervised biases of the primary classifier.")

    st.markdown("### 5. Performance Evaluation")
    st.info("**Proper metrics + statistical reasoning:** The classification model is evaluated using Categorical Accuracy and confusion matrices to audit per-class bias. The anomaly detection performance is monitored via temporal MSE distribution. In this deployment, continuous smoothing (Exponential Moving Average) is applied to per-frame MSE to prevent single-frame glitches from triggering false positive alerts. Confidence calibration (Temperature Scaling) restricts the classifier from becoming overconfident on noisy backgrounds.")


# ── Main UI ─────────────────────────────────────────────────────────────
def main():
    inject_custom_css()

    # Header
    st.markdown(f'<div class="main-header">🎬 {APP_TITLE}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sub-header">{APP_DESCRIPTION}</div>', unsafe_allow_html=True)

    # Sidebar returns config
    anomaly_thresh, temporal_smooth, confidence_calib = render_sidebar()

    view_mode = st.sidebar.radio("🧭 Navigation", ["Inference Pipeline", "Project Framework & Docs"])
    st.sidebar.markdown("---")

    if view_mode == "Project Framework & Docs":
        render_project_details()
        return

    # Check if dummy models are loaded to warn user prominently
    if not os.path.exists("models/cnn_model.keras") or not os.path.exists("models/lstm_model.keras") or not os.path.exists("models/autoencoder.keras"):
        st.error("🚨 **CRITICAL WARNING:** You are currently running randomly initialized 'Demo Models' because the trained `.keras` files are missing from the `models/` folder. **Output predictions will be entirely random (~20% probability for each class) until you supply the trained weights.** Please export your `.keras` weights from your training notebooks and place them in the `models/` directory.")

    # ── Video Upload ────────────────────────────────────────────────────
    st.markdown("### 📤 Upload a Video")
    uploaded = st.file_uploader(
        "Choose a short video clip (.mp4, .avi, .mov)",
        type=["mp4", "avi", "mov"],
        help="Upload a short video (< 30 s recommended) from one of the supported action classes.",
    )

    if uploaded is not None:
        # Save to temp file
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded.read())
        tfile.flush()
        video_path = tfile.name

        # Display uploaded video
        col_vid, col_info = st.columns([2, 1])
        with col_vid:
            st.video(uploaded)
        with col_info:
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            duration = total_frames / fps if fps > 0 else 0
            cap.release()
            st.markdown(
                f"""
                | Property | Value |
                |----------|-------|
                | **Frames** | {total_frames} |
                | **FPS** | {fps:.1f} |
                | **Duration** | {duration:.1f} s |
                | **File size** | {len(uploaded.getvalue()) / 1024:.1f} KB |
                """
            )

        st.markdown("---")

        # ── Run Inference ───────────────────────────────────────────────
        if st.button("🚀 Run Inference", type="primary", use_container_width=True):
            run_inference(
                video_path,
                anomaly_thresh,
                temporal_smooth,
                confidence_calib,
            )

        # Cleanup
        try:
            os.unlink(video_path)
        except Exception:
            pass


# ── Inference pipeline ──────────────────────────────────────────────────
def run_inference(video_path, anomaly_thresh, temporal_smooth, confidence_calib):
    progress = st.progress(0, text="Initializing …")

    # 1 ── Frame Extraction ──────────────────────────────────────────────
    progress.progress(10, text="🎞️ Extracting frames for classification …")
    cls_frames = extract_frames_for_classification(
        video_path, seq_length=SEQ_LENGTH, img_size=CLASSIFICATION_IMG_SIZE
    )

    progress.progress(20, text="🎞️ Extracting frames for anomaly detection …")
    anom_frames = extract_frames_for_anomaly(
        video_path, img_size=ANOMALY_IMG_SIZE, max_frames=30
    )

    # Show frame preview
    st.markdown("### 🖼️ Sampled Frames Preview")
    render_frame_preview(cls_frames, title="Classification Input", max_show=SEQ_LENGTH)

    # 2 ── Preprocessing ─────────────────────────────────────────────────
    progress.progress(30, text="⚙️ Preprocessing frames …")
    cls_input = preprocess_for_classification(cls_frames)
    anom_input = preprocess_for_anomaly(anom_frames)

    # 3 ── Load Models ───────────────────────────────────────────────────
    progress.progress(40, text="📦 Loading classification model …")
    cls_model = load_classification_model()
    progress.progress(50, text="📦 Loading anomaly model …")
    anom_model = load_anomaly_model()

    # 4 ── Classification ────────────────────────────────────────────────
    progress.progress(60, text="🧠 Running classification …")
    predicted_class, confidence, class_probs = classify_video(
        cls_model, cls_input, CLASS_NAMES, calibrate=confidence_calib
    )

    # 5 ── Anomaly Detection ─────────────────────────────────────────────
    progress.progress(75, text="🔍 Running anomaly detection …")
    anomaly_score, per_frame_scores = detect_anomaly(
        anom_model, anom_input, smooth=temporal_smooth
    )

    # 6 ── Score Fusion & Interpretation ─────────────────────────────────
    progress.progress(90, text="🔗 Fusing scores …")
    is_anomalous = anomaly_score > anomaly_thresh
    interpretation = interpret_result(predicted_class, confidence, anomaly_score, anomaly_thresh)

    progress.progress(100, text="✅ Done!")
    time.sleep(0.3)
    progress.empty()

    # ── Results ─────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("## 📊 Results")

    col1, col2, col3 = st.columns(3)
    with col1:
        render_classification_results(predicted_class, confidence)
    with col2:
        render_anomaly_results(anomaly_score, anomaly_thresh)
    with col3:
        render_final_interpretation(interpretation, is_anomalous)

    # Per-class probabilities bar chart
    st.markdown("### 📈 Per-Class Probabilities")
    render_anomaly_chart(CLASS_NAMES, class_probs, per_frame_scores)


# ── Entry point ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
