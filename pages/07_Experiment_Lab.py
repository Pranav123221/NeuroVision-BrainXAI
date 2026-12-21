from theme import apply_theme

apply_theme()
import streamlit as st
import pandas as pd
import numpy as np
import json

from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt

from theme import apply_theme

st.set_page_config(
    page_title="Experiment Lab | NeuroVision",
    page_icon="🧪",
    layout="wide"
)

apply_theme()

st.title("Deep Learning Experiment Lab")
st.caption("EXPERIMENT TRACKING | MODEL REGISTRY | RESEARCH MANAGEMENT")

st.divider()

# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

REGISTRY_FILE = RESULTS_DIR / "experiment_registry.json"

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]


# --------------------------------------------------
# REGISTRY FUNCTIONS
# --------------------------------------------------

def load_experiments():

    if not REGISTRY_FILE.exists():
        return []

    try:
        with open(REGISTRY_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        return data if isinstance(data, list) else []

    except (json.JSONDecodeError, OSError):
        return []


def save_experiments(experiments):

    temporary_file = REGISTRY_FILE.with_suffix(".tmp")

    with open(temporary_file, "w", encoding="utf-8") as file:
        json.dump(experiments, file, indent=4)

    temporary_file.replace(REGISTRY_FILE)


experiments = load_experiments()


# --------------------------------------------------
# MODEL REGISTRY
# --------------------------------------------------

st.subheader("Model Registry")

model_files = (
    list(MODEL_DIR.glob("*.keras"))
    if MODEL_DIR.exists()
    else []
)

col1, col2, col3 = st.columns(3)

col1.metric("Registered Experiments", len(experiments))
col2.metric("Available Model Files", len(model_files))
col3.metric(
    "Completed Experiments",
    sum(e.get("status") == "Completed" for e in experiments)
)

if model_files:

    model_registry = pd.DataFrame([
        {
            "Model File": file.name,
            "Architecture": (
                "ResNet50" if "resnet" in file.name.lower()
                else "Custom CNN" if "cnn" in file.name.lower()
                else "Other"
            ),
            "Size (MB)": round(file.stat().st_size / (1024 ** 2), 2),
            "Last Modified": datetime.fromtimestamp(
                file.stat().st_mtime
            ).strftime("%Y-%m-%d %H:%M")
        }
        for file in model_files
    ])

    st.dataframe(
        model_registry,
        use_container_width=True,
        hide_index=True
    )

else:

    st.info("No trained model files found in the models folder.")

st.divider()


# --------------------------------------------------
# CREATE EXPERIMENT
# --------------------------------------------------

st.subheader("Create New Experiment")

st.write(
    "Define your experimental setup before training or fine-tuning a model."
)

with st.form("experiment_form"):

    experiment_name = st.text_input(
        "Experiment Name",
        placeholder="Example: ResNet50 Fine Tuning - Experiment 01"
    )

    col1, col2 = st.columns(2)

    with col1:

        architecture = st.selectbox(
            "Model Architecture",
            ["Custom CNN", "ResNet50", "Other"]
        )

        optimizer = st.selectbox(
            "Optimizer",
            ["Adam", "AdamW", "SGD", "RMSprop"]
        )

        learning_rate = st.number_input(
            "Learning Rate",
            min_value=0.000001,
            max_value=1.0,
            value=0.001,
            format="%.6f"
        )

        batch_size = st.selectbox(
            "Batch Size",
            [8, 16, 32, 64, 128]
        )

    with col2:

        epochs = st.number_input(
            "Epochs",
            min_value=1,
            max_value=500,
            value=20
        )

        image_size = st.selectbox(
            "Input Image Size",
            ["224 × 224", "256 × 256", "128 × 128"]
        )

        augmentation = st.selectbox(
            "Data Augmentation",
            ["Enabled", "Disabled"]
        )

        dataset_version = st.text_input(
            "Dataset Version",
            value="Brain Tumor MRI Dataset"
        )

    notes = st.text_area(
        "Research Notes",
        placeholder="Describe the objective, changes and hypotheses..."
    )

    submitted = st.form_submit_button(
        "Create Experiment",
        use_container_width=True
    )

    if submitted:

        if not experiment_name.strip():
            st.error("Please enter an experiment name.")

        else:

            experiment_id = (
                "NV-"
                + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            )

            new_experiment = {
                "experiment_id": experiment_id,
                "name": experiment_name.strip(),
                "architecture": architecture,
                "optimizer": optimizer,
                "learning_rate": learning_rate,
                "batch_size": batch_size,
                "epochs": int(epochs),
                "image_size": image_size,
                "augmentation": augmentation,
                "dataset_version": dataset_version,
                "notes": notes,
                "status": "Planned",
                "created_at": datetime.now().isoformat(
                    timespec="seconds"
                ),
                "metrics": None
            }

            experiments.append(new_experiment)
            save_experiments(experiments)

            st.success(
                f"Experiment created successfully: {experiment_id}"
            )

            st.rerun()


st.divider()


# --------------------------------------------------
# RECORD ACTUAL RESULTS
# --------------------------------------------------

st.subheader("Record Experimental Results")

planned_experiments = [
    experiment
    for experiment in experiments
    if experiment.get("status") != "Completed"
]

if planned_experiments:

    experiment_options = {
        f"{e['name']} ({e['experiment_id']})": e["experiment_id"]
        for e in planned_experiments
    }

    with st.form("results_form"):

        selected_experiment = st.selectbox(
            "Select Experiment",
            list(experiment_options.keys())
        )

        st.caption(
            "Enter actual results from your training and evaluation runs."
        )

        accuracy = st.number_input(
            "Test Accuracy (%)",
            min_value=0.0,
            max_value=100.0,
            value=0.0,
            step=0.1
        )

        precision = st.number_input(
            "Weighted Precision (%)",
            min_value=0.0,
            max_value=100.0,
            value=0.0,
            step=0.1
        )

        recall = st.number_input(
            "Weighted Recall (%)",
            min_value=0.0,
            max_value=100.0,
            value=0.0,
            step=0.1
        )

        f1_score = st.number_input(
            "Weighted F1 Score (%)",
            min_value=0.0,
            max_value=100.0,
            value=0.0,
            step=0.1
        )

        training_time = st.number_input(
            "Training Time (minutes)",
            min_value=0.0,
            value=0.0,
            step=1.0
        )

        result_notes = st.text_area(
            "Evaluation Notes",
            placeholder="Record observations and limitations..."
        )

        results_submitted = st.form_submit_button(
            "Save Actual Results",
            use_container_width=True
        )

        if results_submitted:

            experiment_id = experiment_options[selected_experiment]

            for experiment in experiments:

                if experiment["experiment_id"] == experiment_id:

                    experiment["metrics"] = {
                        "accuracy": accuracy,
                        "precision": precision,
                        "recall": recall,
                        "f1_score": f1_score,
                        "training_time_minutes": training_time,
                        "evaluation_notes": result_notes
                    }

                    experiment["status"] = "Completed"

                    experiment["completed_at"] = (
                        datetime.now().isoformat(timespec="seconds")
                    )

                    break

            save_experiments(experiments)

            st.success("Experimental results saved.")
            st.rerun()

else:

    st.info(
        "No pending experiments. Create a new experiment to record results."
    )


st.divider()


# --------------------------------------------------
# EXPERIMENT HISTORY
# --------------------------------------------------

st.subheader("Experiment History")

if experiments:

    history_df = pd.DataFrame([
        {
            "Experiment ID": e.get("experiment_id"),
            "Name": e.get("name"),
            "Architecture": e.get("architecture"),
            "Optimizer": e.get("optimizer"),
            "Learning Rate": e.get("learning_rate"),
            "Epochs": e.get("epochs"),
            "Status": e.get("status"),
            "Created": e.get("created_at")
        }
        for e in experiments
    ])

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    selected_history = st.selectbox(
        "Inspect Experiment Details",
        [
            f"{e['name']} | {e['experiment_id']}"
            for e in experiments
        ]
    )

    selected_id = selected_history.split(" | ")[-1]

    selected_record = next(
        e for e in experiments
        if e["experiment_id"] == selected_id
    )

    with st.expander("Experiment Configuration and Details"):

        st.json(selected_record)

else:

    st.info("Your experiment history will appear here.")


st.divider()


# --------------------------------------------------
# EXPERIMENT COMPARISON
# --------------------------------------------------

st.subheader("Experiment Comparison")

completed_experiments = [
    e for e in experiments
    if e.get("status") == "Completed"
    and e.get("metrics") is not None
]

if len(completed_experiments) >= 1:

    comparison_data = []

    for experiment in completed_experiments:

        metrics = experiment["metrics"]

        comparison_data.append({
            "Experiment": experiment["name"],
            "Architecture": experiment["architecture"],
            "Accuracy": metrics["accuracy"],
            "Precision": metrics["precision"],
            "Recall": metrics["recall"],
            "F1 Score": metrics["f1_score"]
        })

    comparison_df = pd.DataFrame(comparison_data)

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True
    )

    selected_comparisons = st.multiselect(
        "Select Experiments to Compare",
        comparison_df["Experiment"].tolist(),
        default=comparison_df["Experiment"].tolist()[:4]
    )

    if selected_comparisons:

        plot_df = comparison_df[
            comparison_df["Experiment"].isin(selected_comparisons)
        ]

        fig, ax = plt.subplots(figsize=(11, 5))

        plot_df.set_index("Experiment")[
            ["Accuracy", "Precision", "Recall", "F1 Score"]
        ].plot(
            kind="bar",
            ax=ax,
            color=["#3B82F6", "#8B5CF6", "#06B6D4", "#10B981"]
        )

        ax.set_title("Experimental Performance Comparison")
        ax.set_ylabel("Score (%)")
        ax.set_ylim(0, 100)
        ax.tick_params(axis="x", rotation=25)
        ax.legend(loc="lower right")
        ax.grid(axis="y", alpha=0.2)

        st.pyplot(fig)
        plt.close(fig)

else:

    st.info(
        "Record actual results for at least one experiment "
        "to unlock performance comparison."
    )


st.divider()


# --------------------------------------------------
# EXPORT
# --------------------------------------------------

st.subheader("Export Research Records")

if experiments:

    col1, col2 = st.columns(2)

    with col1:

        json_data = json.dumps(
            experiments,
            indent=4
        )

        st.download_button(
            "Download Experiment Registry JSON",
            data=json_data,
            file_name="neurovision_experiment_registry.json",
            mime="application/json",
            use_container_width=True
        )

    with col2:

        st.download_button(
            "Download Experiment History CSV",
            data=history_df.to_csv(index=False),
            file_name="neurovision_experiment_history.csv",
            mime="text/csv",
            use_container_width=True
        )

else:

    st.caption("Create an experiment before exporting records.")


st.caption(
    "NeuroVision Research Platform | Local Experiment Tracking"
)
