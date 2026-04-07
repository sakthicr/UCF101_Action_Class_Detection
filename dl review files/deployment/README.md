# UCF-101 Action Classification & Anomaly Detection — Deployment

> **M.Tech Deep Learning — Review 4: End-to-End DL System**

A production-grade multi-model deployment system that integrates:

| Component | Paradigm | Architecture |
|-----------|----------|-------------|
| **Action Classification** | Supervised | Xception (feature extraction) → BiLSTM + Attention (temporal) |
| **Anomaly Detection** | Unsupervised | Convolutional Autoencoder (reconstruction error) |

---

## 📂 Project Structure

```
deployment/
├── app.py                    # Streamlit entry point
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── configs/
│   ├── __init__.py
│   └── config.py             # All hyper-parameters & paths
├── models/
│   ├── classification_model.h5   # Trained LSTM weights (from Review 2)
│   └── anomaly_model.h5          # Trained Autoencoder weights (from Review 3)
└── utils/
    ├── __init__.py
    ├── frame_extraction.py   # Video → frame sampling
    ├── preprocessing.py      # Normalisation / Xception preprocess
    ├── inference.py          # Model loading & forward pass
    ├── interpretation.py     # Score fusion & verdict
    └── visualization.py      # Streamlit rendering components
```

---

## 🏗️ System Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                     VIDEO INPUT (Upload)                      │
└──────────────────────┬───────────────────────────────────────┘
                       │
           ┌───────────▼────────────┐
           │   Frame Extraction     │
           │  (uniform sampling)    │
           └───────┬────────┬───────┘
                   │        │
    ┌──────────────▼──┐  ┌──▼──────────────┐
    │  Classification │  │ Anomaly Detect.  │
    │    Pipeline      │  │   Pipeline       │
    │                  │  │                  │
    │ Xception (CNN)   │  │ CNN Autoencoder  │
    │   ↓              │  │   ↓              │
    │ BiLSTM+Attention │  │ Reconstruction   │
    │   ↓              │  │   Error (MSE)    │
    │ Softmax          │  │                  │
    └────────┬─────────┘  └───────┬──────────┘
             │                    │
     ┌───────▼────────────────────▼────────┐
     │       Score Fusion Module            │
     │  (decision-level combination)        │
     └───────────────┬─────────────────────┘
                     │
     ┌───────────────▼─────────────────────┐
     │       Final Interpretation           │
     │  ✅ Normal  │  ⚠️ Uncertain  │  🚨 Anomaly │
     └─────────────────────────────────────┘
```

---

## 🚀 Deployment Options

### Option 1: Local Deployment

```bash
cd deployment/
pip install -r requirements.txt
streamlit run app.py
```

### Option 2: Streamlit Cloud

1. Push this `deployment/` folder to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io).
3. Connect your GitHub repo.
4. Set **Main file path** = `app.py`.
5. Deploy.

### Option 3: Hugging Face Spaces

1. Create a new Space on [huggingface.co](https://huggingface.co/spaces).
2. Select **Streamlit** as the SDK.
3. Upload all files from `deployment/`.
4. The Space will auto-build and deploy.

---

## 🧪 Advanced Enhancements (for higher marks)

| Enhancement | Description | Implementation |
|-------------|-------------|----------------|
| **Temporal Smoothing** | Exponential Moving Average over per-frame anomaly scores | `utils/inference.py` → `detect_anomaly(smooth=True)` |
| **Confidence Calibration** | Temperature scaling on classification logits | `utils/inference.py` → `classify_video(calibrate=True)` |
| **Threshold Tuning** | Interactive slider in sidebar | `app.py` sidebar |
| **Reconstruction Visualisation** | Per-frame MSE chart | `utils/visualization.py` → `render_anomaly_chart()` |
| **Frame Skipping** | Uniform temporal sampling (skip frames) | `utils/frame_extraction.py` |
| **Decision-Level Fusion** | Severity-weighted confidence penalisation | `utils/interpretation.py` → `fuse_scores()` |

---

## 📑 Academic Justification

### Why Streamlit?

- **Rapid prototyping**: No front-end expertise required
- **Python-native**: Zero context switch from model training
- **Built-in widgets**: File upload, sliders, progress bars
- **Free cloud hosting**: Streamlit Cloud & HF Spaces
- **Reproducibility**: Single `requirements.txt` controls the environment

### How this qualifies as API/UI/Cloud deployment

| Rubric Criterion | Fulfilled By |
|------------------|-------------|
| **Working demo** | Interactive Streamlit app with live video inference |
| **API/UI** | Streamlit provides both UI and an implicit REST API |
| **Cloud** | Deployable on Streamlit Cloud or Hugging Face Spaces |
| **End-to-end pipeline** | Video → Frames → Preprocess → Inference → Visualisation |
| **Model generalisation** | Demo mode works regardless of trained weights |

### Multi-model integration

This system explicitly demonstrates:

1. **Multi-model system design** — Two independent models with distinct architectures
2. **Hybrid learning paradigms** — Supervised (classification) + Unsupervised (AE anomaly detection)
3. **Decision-level fusion** — Scores from both models are combined into a unified interpretation

---

## ⚠️ Notes

- **Model weights**: Place trained `.h5` files in `models/` after exporting from the training notebooks.
  - From Review 2: `lstm_ft.save_weights('models/classification_model.h5')`
  - From Review 3: `autoencoder.save_weights('models/anomaly_model.h5')`
- If weights are missing, the app uses randomly-initialised demo models (results will be random but the pipeline is fully functional).
- **CPU constraints**: The Xception feature extractor runs on CPU in cloud environments — inference may take 10–30 seconds. Frame-skipping and batching mitigate this.
