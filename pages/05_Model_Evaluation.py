from theme import apply_theme

apply_theme()

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
    auc
)
from sklearn.preprocessing import label_binarize

from theme import apply_theme


# =========================================================
# INITIALIZATION
# =========================================================

apply_theme()

st.title("Model Evaluation Lab")
st.caption(
    "Quantitative Evaluation | Classification Metrics | "
    "ROC Analysis | Model Benchmarking"
)

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

NUM_CLASSES = len(CLASSES)


# =========================================================
# EVALUATION FUNCTIONS
# =========================================================

def validate_model_data(model_name, model_data):

    if not isinstance(model_data, dict):
        raise ValueError(f"{model_name}: Invalid model data.")

    required = ["y_true", "y_pred", "y_prob"]

    for key in required:
        if key not in model_data:
            raise ValueError(
                f"{model_name}: Missing required field '{key}'."
            )

    y_true = np.asarray(model_data["y_true"], dtype=int)
    y_pred = np.asarray(model_data["y_pred"], dtype=int)
    y_prob = np.asarray(model_data["y_prob"], dtype=float)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("Labels must be one-dimensional arrays.")

    if len(y_true) == 0:
        raise ValueError("Evaluation dataset is empty.")

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred lengths do not match.")

    if y_prob.shape != (len(y_true), NUM_CLASSES):
        raise ValueError(
            f"y_prob must have shape (N, {NUM_CLASSES})."
        )

    if not np.isfinite(y_prob).all():
        raise ValueError("Probability array contains invalid values.")

    if np.any(y_prob < 0) or np.any(y_prob > 1):
        raise ValueError(
            "Probabilities must be between 0 and 1."
        )

    if not np.allclose(
        y_prob.sum(axis=1),
        1.0,
        atol=1e-3
    ):
        raise ValueError(
            "Each probability row must sum approximately to 1."
        )

    if (
        np.any(y_true < 0)
        or np.any(y_true >= NUM_CLASSES)
        or np.any(y_pred < 0)
        or np.any(y_pred >= NUM_CLASSES)
    ):
        raise ValueError("Class indices must be between 0 and 3.")

    # Predictions should correspond to the probability argmax.
    if not np.array_equal(y_pred, np.argmax(y_prob, axis=1)):
        raise ValueError(
            "y_pred does not match argmax(y_prob). "
            "Check class ordering and prediction export."
        )

    return y_true, y_pred, y_prob


def calculate_metrics(y_true, y_pred, y_prob):

    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred,
            average="weighted",
            zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred,
            average="weighted",
            zero_division=0
        ),
        "F1 Score": f1_score(
            y_true, y_pred,
            average="weighted",
            zero_division=0
        )
    }

    present_classes = np.unique(y_true)

    try:
        if len(present_classes) == NUM_CLASSES:
            metrics["ROC-AUC"] = roc_auc_score(
                y_true,
                y_prob,
                multi_class="ovr",
                average="macro"
            )
        else:
            metrics["ROC-AUC"] = np.nan

    except ValueError:
        metrics["ROC-AUC"] = np.nan

    return metrics


def calculate_classification_report(y_true, y_pred):

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASSES,
        output_dict=True,
        zero_division=0
    )

    return pd.DataFrame(report).T


# =========================================================
# DATA UPLOAD
# =========================================================

st.subheader("Evaluation Dataset")

st.info(
    "Upload the JSON file exported from your Colab test-set "
    "evaluation. Use predictions from the held-out Testing split."
)

uploaded_json = st.file_uploader(
    "Upload Model Evaluation JSON",
    type=["json"]
)


# =========================================================
# SAMPLE FORMAT
# =========================================================

with st.expander("View Required JSON Format"):

    example = {
        "classes": CLASSES,
        "models": {
            "Custom CNN": {
                "y_true": [0, 1, 2, 3],
                "y_pred": [0, 1, 2, 3],
                "y_prob": [
                    [0.90, 0.03, 0.04, 0.03],
                    [0.02, 0.90, 0.05, 0.03],
                    [0.03, 0.02, 0.90, 0.05],
                    [0.02, 0.03, 0.05, 0.90]
                ]
            }
        }
    }

    st.json(example)

    st.caption(
        "The example is only a format illustration, not real "
        "NeuroVision model performance."
    )


# =========================================================
# LOAD AND VALIDATE JSON
# =========================================================

if uploaded_json is None:

    st.warning(
        "Upload your actual evaluation JSON to generate "
        "metrics and comparison charts."
    )

    st.stop()


try:

    raw_data = json.load(uploaded_json)

    if raw_data.get("classes", CLASSES) != CLASSES:
        raise ValueError(
            "JSON class order must match NeuroVision class order: "
            + ", ".join(CLASSES)
        )

    if "models" not in raw_data:
        raise ValueError("JSON must contain a 'models' dictionary.")

    model_data = raw_data["models"]

    if not isinstance(model_data, dict) or not model_data:
        raise ValueError("No model evaluation records found.")

    evaluated_models = {}

    for model_name, data in model_data.items():

        y_true, y_pred, y_prob = validate_model_data(
            model_name,
            data
        )

        evaluated_models[model_name] = {
            "y_true": y_true,
            "y_pred": y_pred,
            "y_prob": y_prob,
            "metrics": calculate_metrics(
                y_true,
                y_pred,
                y_prob
            )
        }

    st.success(
        f"Successfully loaded {len(evaluated_models)} model evaluation(s)."
    )

except (ValueError, TypeError, KeyError, json.JSONDecodeError) as error:

    st.error(f"Evaluation data error: {error}")
    st.stop()


# =========================================================
# MODEL SELECTION
# =========================================================

st.divider()
st.subheader("Evaluation Configuration")

model_names = list(evaluated_models.keys())

selected_model = st.selectbox(
    "Select Model for Detailed Analysis",
    model_names
)

selected = evaluated_models[selected_model]

y_true = selected["y_true"]
y_pred = selected["y_pred"]
y_prob = selected["y_prob"]


# =========================================================
# PRIMARY METRICS
# =========================================================

st.divider()
st.subheader(f"{selected_model} — Performance Metrics")

metrics = selected["metrics"]

m1, m2, m3, m4, m5 = st.columns(5)

m1.metric("Accuracy", f"{metrics['Accuracy'] * 100:.2f}%")
m2.metric("Precision", f"{metrics['Precision'] * 100:.2f}%")
m3.metric("Recall", f"{metrics['Recall'] * 100:.2f}%")
m4.metric("F1 Score", f"{metrics['F1 Score'] * 100:.2f}%")

if np.isfinite(metrics["ROC-AUC"]):
    m5.metric("ROC-AUC", f"{metrics['ROC-AUC']:.4f}")
else:
    m5.metric("ROC-AUC", "N/A")

st.caption(
    f"Evaluation samples: {len(y_true):,} | "
    f"Classification classes: {NUM_CLASSES}"
)


# =========================================================
# CONFUSION MATRIX
# =========================================================

st.divider()
st.subheader("Confusion Matrix")

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(NUM_CLASSES))
)

fig, ax = plt.subplots(figsize=(8, 6))

image = ax.imshow(
    cm,
    interpolation="nearest",
    cmap="Blues"
)

ax.set_title(f"{selected_model} — Confusion Matrix")
ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")

ax.set_xticks(range(NUM_CLASSES))
ax.set_yticks(range(NUM_CLASSES))

ax.set_xticklabels(CLASSES, rotation=25, ha="right")
ax.set_yticklabels(CLASSES)

for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):

        ax.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            color="black"
        )

fig.colorbar(image, ax=ax)
plt.tight_layout()

st.pyplot(fig)
plt.close(fig)


# =========================================================
# CLASSIFICATION REPORT
# =========================================================

st.divider()
st.subheader("Per-Class Classification Report")

report_df = calculate_classification_report(
    y_true,
    y_pred
)

st.dataframe(
    report_df.round(4),
    use_container_width=True
)


# =========================================================
# ROC CURVE
# =========================================================

st.divider()
st.subheader("Multiclass ROC Curve — One-vs-Rest")

y_true_binary = label_binarize(
    y_true,
    classes=list(range(NUM_CLASSES))
)

fig, ax = plt.subplots(figsize=(9, 6))

roc_results = {}

for class_index, class_name in enumerate(CLASSES):

    # ROC is undefined if a class has no positive or
    # no negative samples in the evaluation dataset.
    binary_targets = y_true_binary[:, class_index]

    if len(np.unique(binary_targets)) < 2:
        continue

    fpr, tpr, _ = roc_curve(
        binary_targets,
        y_prob[:, class_index]
    )

    class_auc = auc(fpr, tpr)

    roc_results[class_name] = class_auc

    ax.plot(
        fpr,
        tpr,
        label=f"{class_name.capitalize()} (AUC = {class_auc:.3f})"
    )

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title(f"{selected_model} — ROC Analysis")

ax.legend()
ax.grid(alpha=0.2)

plt.tight_layout()

st.pyplot(fig)
plt.close(fig)


# =========================================================
# MODEL COMPARISON
# =========================================================

st.divider()
st.subheader("Model Benchmark Comparison")

comparison_records = []

for name, data in evaluated_models.items():

    record = {
        "Model": name,
        "Test Samples": len(data["y_true"])
    }

    record.update(data["metrics"])

    comparison_records.append(record)

comparison_df = pd.DataFrame(comparison_records)

st.dataframe(
    comparison_df.round(4),
    use_container_width=True,
    hide_index=True
)

metric_options = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC"
]

selected_metric = st.selectbox(
    "Select Metric for Comparison",
    metric_options
)

fig, ax = plt.subplots(figsize=(9, 4))

plot_data = comparison_df.dropna(
    subset=[selected_metric]
)

if not plot_data.empty:

    ax.bar(
        plot_data["Model"],
        plot_data[selected_metric]
    )

    ax.set_ylabel(selected_metric)
    ax.set_title(f"Model Comparison — {selected_metric}")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.2)

    plt.xticks(rotation=15)
    plt.tight_layout()

    st.pyplot(fig)

else:

    st.info("The selected metric is unavailable.")

plt.close(fig)


# =========================================================
# ERROR ANALYSIS
# =========================================================

st.divider()
st.subheader("Misclassification Analysis")

error_indices = np.where(
    y_true != y_pred
)[0]

total_errors = len(error_indices)

st.metric(
    "Misclassified Samples",
    f"{total_errors:,}"
)

if total_errors > 0:

    error_df = pd.DataFrame({
        "Sample Index": error_indices,
        "Actual Class": [
            CLASSES[y_true[i]]
            for i in error_indices
        ],
        "Predicted Class": [
            CLASSES[y_pred[i]]
            for i in error_indices
        ],
        "Predicted Confidence (%)": [
            round(float(np.max(y_prob[i])) * 100, 2)
            for i in error_indices
        ]
    })

    st.dataframe(
        error_df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Misclassification Report",
        data=error_df.to_csv(index=False).encode("utf-8"),
        file_name=f"{selected_model}_misclassification_report.csv",
        mime="text/csv"
    )

else:

    st.success("No misclassified samples in this evaluation dataset.")


# =========================================================
# EXPORT EVALUATION RESULTS
# =========================================================

st.divider()
st.subheader("Export Evaluation Results")

st.download_button(
    "Download Model Comparison CSV",
    data=comparison_df.to_csv(index=False).encode("utf-8"),
    file_name="neurovision_model_comparison.csv",
    mime="text/csv",
    use_container_width=True
)

st.caption(
    "NeuroVision Evaluation Lab | "
    "Metrics calculated from uploaded held-out predictions."
)

st.warning(
    "Evaluation metrics describe performance on the supplied dataset. "
    "They do not establish clinical validity or patient-level "
    "generalization."
)
