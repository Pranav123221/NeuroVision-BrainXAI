from theme import apply_theme

apply_theme()
import streamlit as st
import pandas as pd
import json
from pathlib import Path

# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

CLASSES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]

MODELS = {
    "Custom CNN": MODEL_DIR / "custom_cnn.keras",
    "ResNet50": MODEL_DIR / "resnet50.keras"
}

st.title("Research Dashboard")
st.caption("NEUROVISION / MODEL INTELLIGENCE & RESEARCH ANALYTICS")

st.divider()

# =====================================================
# MODEL REGISTRY
# =====================================================

st.subheader("Model Registry")

model_data = []

for name, path in MODELS.items():
    available = path.exists()

    model_data.append({
        "Model Architecture": name,
        "Status": "Available" if available else "Missing",
        "Model File": path.name,
        "File Size (MB)": (
            round(path.stat().st_size / (1024 * 1024), 2)
            if available else None
        )
    })

model_df = pd.DataFrame(model_data)

total_models = len(MODELS)
available_models = sum(path.exists() for path in MODELS.values())

c1, c2, c3, c4 = st.columns(4)

c1.metric("Registered Models", total_models)
c2.metric("Available Models", available_models)
c3.metric("Classification Classes", len(CLASSES))
c4.metric("Input Resolution", "224 × 224")

st.dataframe(
    model_df,
    use_container_width=True,
    hide_index=True
)

st.divider()

# =====================================================
# MODEL STATUS
# =====================================================

st.subheader("Model Availability")

for name, path in MODELS.items():

    col1, col2 = st.columns([3, 1])

    col1.write(f"**{name}**")

    if path.exists():
        col2.success("Ready")
    else:
        col2.error("Not Found")

st.divider()

# =====================================================
# CLASSIFICATION OVERVIEW
# =====================================================

st.subheader("Classification Architecture")

class_df = pd.DataFrame({
    "Class Index": range(len(CLASSES)),
    "Classification Category": CLASSES
})

st.dataframe(
    class_df,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "The models produce four output scores corresponding to these classes."
)

st.divider()

# =====================================================
# EXPERIMENT RESULTS
# =====================================================

st.subheader("Experiment Results")

result_files = list(RESULTS_DIR.glob("*.json")) if RESULTS_DIR.exists() else []

if result_files:

    selected_file = st.selectbox(
        "Select Experiment Result",
        result_files,
        format_func=lambda x: x.name
    )

    try:
        with open(selected_file, "r", encoding="utf-8") as file:
            experiment_data = json.load(file)

        st.json(experiment_data)

    except (json.JSONDecodeError, OSError) as error:
        st.error(f"Unable to read experiment results: {error}")

else:
    st.info(
        "No experiment result JSON files found. "
        "Export your actual Colab evaluation results into the results folder."
    )

st.divider()

# =====================================================
# PROJECT ENVIRONMENT
# =====================================================

st.subheader("Research Environment")

environment = pd.DataFrame({
    "Component": [
        "Deep Learning Framework",
        "Application Framework",
        "Image Resolution",
        "Model Architectures",
        "Classification Type"
    ],
    "Configuration": [
        "TensorFlow / Keras",
        "Streamlit",
        "224 × 224 × 3",
        "Custom CNN / ResNet50",
        "Multi-class Classification"
    ]
})

st.dataframe(
    environment,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "NeuroVision | Research Analytics | Educational Prototype"
)

