"""
Visualization Module
=====================
All Streamlit-rendered UI components for displaying results.
"""

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt


def render_frame_preview(frames: np.ndarray, title: str = "Frames", max_show: int = 10):
    """Show a grid of sampled frames."""
    n = min(len(frames), max_show)
    cols = st.columns(n)
    for i, c in enumerate(cols[:n]):
        with c:
            st.image(frames[i], caption=f"F{i+1}", use_container_width=True)


def render_classification_results(predicted_class: str, confidence: float):
    """Render a metric card for the classification result."""
    st.markdown(
        f"""
        <div class="metric-card">
            <h3>🏷️ Predicted Action</h3>
            <h1>{predicted_class}</h1>
            <h3>Confidence: {confidence:.1%}</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_anomaly_results(anomaly_score: float, threshold: float):
    """Render a metric card for the anomaly score."""
    colour = "#11998e" if anomaly_score <= threshold else "#eb3349"
    label = "Normal" if anomaly_score <= threshold else "Anomalous"
    st.markdown(
        f"""
        <div class="metric-card" style="background: linear-gradient(135deg, {colour} 0%, #38ef7d 100%);">
            <h3>🔍 Anomaly Score</h3>
            <h1>{anomaly_score:.5f}</h1>
            <h3>{label} (thresh: {threshold:.4f})</h3>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_final_interpretation(interpretation: str, is_anomalous: bool):
    """Render the final fused interpretation."""
    css_class = "result-anomaly" if is_anomalous else "result-normal"
    verdict = "🚨 ANOMALOUS" if is_anomalous else "✅ NORMAL"
    st.markdown(
        f'<div class="{css_class}">{verdict}</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown(interpretation)


def render_anomaly_chart(
    class_names: list,
    class_probs: np.ndarray,
    per_frame_scores: np.ndarray,
):
    """Render bar chart for class probs and line chart for per-frame anomaly."""
    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(5, 3))
        colours = plt.cm.viridis(np.linspace(0.3, 0.9, len(class_names)))
        bars = ax.barh(class_names, class_probs, color=colours)
        ax.set_xlabel("Probability")
        ax.set_title("Class Probabilities")
        ax.set_xlim(0, 1)
        for bar, p in zip(bars, class_probs):
            ax.text(
                bar.get_width() + 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{p:.2%}",
                va="center",
                fontsize=8,
            )
        plt.tight_layout()
        st.pyplot(fig)

    with col2:
        fig2, ax2 = plt.subplots(figsize=(5, 3))
        ax2.plot(per_frame_scores, marker="o", markersize=4, linewidth=1.5, color="#eb3349")
        ax2.axhline(y=np.mean(per_frame_scores), linestyle="--", color="#1f77b4", label="Mean")
        ax2.set_xlabel("Frame Index")
        ax2.set_ylabel("Reconstruction Error (MSE)")
        ax2.set_title("Per-Frame Anomaly Scores")
        ax2.legend()
        plt.tight_layout()
        st.pyplot(fig2)
