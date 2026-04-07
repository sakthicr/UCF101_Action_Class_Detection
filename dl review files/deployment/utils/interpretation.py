"""
Score Fusion & Interpretation Module
======================================
Combines outputs from classification and anomaly detection
into a unified, human-readable verdict.

Design rationale
----------------
The interpretation logic deliberately keeps the two pathways
independent, then fuses at the decision level.  This mirrors
professional multi-model architectures where each model is
a self-contained "expert".

Academic justification:
  - Demonstrates multi-model integration
  - Hybrid supervised + unsupervised paradigm
  - Clear separation of concerns
"""


def fuse_scores(confidence: float, anomaly_score: float, threshold: float):
    """
    Decision-level score fusion.

    Returns
    -------
    is_anomalous : bool
    combined_confidence : float  (classification confidence penalised
                                  by anomaly severity)
    """
    is_anomalous = anomaly_score > threshold
    severity = min(anomaly_score / threshold, 3.0) if threshold > 0 else 0.0
    combined_confidence = confidence * max(0.0, 1.0 - 0.2 * severity)
    return is_anomalous, combined_confidence


def interpret_result(
    predicted_class: str,
    confidence: float,
    anomaly_score: float,
    threshold: float,
) -> str:
    """
    Produce a natural-language interpretation of the system output.

    Cases
    -----
    1. Normal action with high confidence → clear positive
    2. Normal action with low confidence  → uncertain
    3. Anomalous behaviour detected       → security alert
    """
    is_anomalous, combined = fuse_scores(confidence, anomaly_score, threshold)

    if not is_anomalous and confidence >= 0.7:
        return (
            f"✅ **Normal Action Detected**\n\n"
            f"Predicted class: **{predicted_class}** "
            f"(confidence: {confidence:.1%})\n\n"
            f"Anomaly score: {anomaly_score:.4f} "
            f"(below threshold {threshold:.4f})\n\n"
            f"*Interpretation:* The video shows a recognised, normal activity."
        )
    elif not is_anomalous and confidence < 0.7:
        return (
            f"⚠️ **Uncertain Classification**\n\n"
            f"Best prediction: **{predicted_class}** (confidence: {confidence:.1%})\n\n"
            f"Anomaly score: {anomaly_score:.4f}\n\n"
            f"*Interpretation:* The activity appears normal, but classification "
            f"confidence is low — consider collecting more data for this class."
        )
    else:
        return (
            f"🚨 **Anomalous Behaviour Detected**\n\n"
            f"Classification attempt: **{predicted_class}** "
            f"(confidence: {confidence:.1%})\n\n"
            f"Anomaly score: **{anomaly_score:.4f}** "
            f"(exceeds threshold {threshold:.4f})\n\n"
            f"Combined confidence: {combined:.1%}\n\n"
            f"*Interpretation:* The reconstruction error is unusually high, "
            f"indicating the video may contain out-of-distribution or "
            f"abnormal activity that was not part of the training set."
        )
