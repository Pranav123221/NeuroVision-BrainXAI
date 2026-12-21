from theme import apply_theme

apply_theme()
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from theme import apply_theme

# =========================================================
# INITIALIZATION
# =========================================================

apply_theme()

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
HISTORY_FILE = RESULTS_DIR / "prediction_history.json"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

st.title("Prediction History")
st.caption("Inference Records | Prediction Analytics | Model Usage")


# =========================================================
# STORAGE FUNCTIONS
# =========================================================

def load_history():
    if not HISTORY_FILE.exists():
        return []

    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        return data if isinstance(data, list) else []

    except (json.JSONDecodeError, OSError):
        st.error("History file could not be read. Check the JSON file.")
        return []


def save_history(records):
    temporary_file = HISTORY_FILE.with_suffix(".tmp")

    with open(temporary_file, "w", encoding="utf-8") as file:
        json.dump(records, file, indent=4)

    temporary_file.replace(HISTORY_FILE)


# =========================================================
# AUTOMATIC HISTORY SYNCHRONIZATION
# =========================================================

pending_record = st.session_state.pop(
    "pending_history_record",
    None
)

if pending_record is not None:

    records = load_history()

    existing_ids = {
        record.get("id") for record in records
    }

    if pending_record.get("id") not in existing_ids:
        records.insert(0, pending_record)
        save_history(records)

history = load_history()


# =========================================================
# EMPTY STATE
# =========================================================

if not history:

    st.info(
        "No prediction records found. "
        "Run an MRI analysis to generate your first record."
    )

    st.stop()


# =========================================================
# DATAFRAME
# =========================================================

df = pd.DataFrame(history)

required_columns = [
    "id",
    "timestamp",
    "filename",
    "model",
    "predicted_class",
    "confidence"
]

for column in required_columns:
    if column not in df.columns:
        df[column] = None

df["confidence"] = pd.to_numeric(
    df["confidence"],
    errors="coerce"
)

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce"
)


# =========================================================
# FILTERS
# =========================================================

st.subheader("Record Filters")

filter_col1, filter_col2, filter_col3 = st.columns(3)

with filter_col1:
    model_filter = st.selectbox(
        "Model",
        ["All"] + sorted(
            df["model"].dropna().unique().tolist()
        )
    )

with filter_col2:
    class_filter = st.selectbox(
        "Predicted Class",
        ["All"] + sorted(
            df["predicted_class"].dropna().unique().tolist()
        )
    )

with filter_col3:
    confidence_filter = st.slider(
        "Minimum Confidence (%)",
        min_value=0,
        max_value=100,
        value=0
    )

filtered_df = df.copy()

if model_filter != "All":
    filtered_df = filtered_df[
        filtered_df["model"] == model_filter
    ]

if class_filter != "All":
    filtered_df = filtered_df[
        filtered_df["predicted_class"] == class_filter
    ]

filtered_df = filtered_df[
    filtered_df["confidence"] >= confidence_filter
]


# =========================================================
# OVERVIEW METRICS
# =========================================================

st.divider()
st.subheader("Prediction Analytics")

metric1, metric2, metric3, metric4 = st.columns(4)

metric1.metric(
    "Total Predictions",
    len(history)
)

metric2.metric(
    "Filtered Records",
    len(filtered_df)
)

metric3.metric(
    "Average Confidence",
    f"{df['confidence'].mean():.2f}%"
    if df["confidence"].notna().any()
    else "N/A"
)

metric4.metric(
    "Models Used",
    df["model"].nunique()
)

st.divider()


# =========================================================
# PREDICTION RECORDS
# =========================================================

st.subheader("Prediction Records")

display_df = filtered_df[
    [
        "timestamp",
        "filename",
        "model",
        "predicted_class",
        "confidence"
    ]
].copy()

display_df["timestamp"] = (
    display_df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
)

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True
)


# =========================================================
# CLASS DISTRIBUTION
# =========================================================

chart_col1, chart_col2 = st.columns(2)

with chart_col1:

    st.subheader("Predicted Class Distribution")

    class_counts = filtered_df[
        "predicted_class"
    ].value_counts()

    if not class_counts.empty:

        fig, ax = plt.subplots(figsize=(7, 4))

        ax.bar(
            class_counts.index.str.capitalize(),
            class_counts.values
        )

        ax.set_ylabel("Prediction Count")
        ax.set_xlabel("Predicted Class")
        ax.grid(axis="y", alpha=0.2)

        plt.xticks(rotation=15)
        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    else:
        st.info("No class data available for this filter.")


# =========================================================
# MODEL USAGE
# =========================================================

with chart_col2:

    st.subheader("Model Usage Distribution")

    model_counts = filtered_df["model"].value_counts()

    if not model_counts.empty:

        fig, ax = plt.subplots(figsize=(7, 4))

        ax.pie(
            model_counts.values,
            labels=model_counts.index,
            autopct="%1.1f%%",
            startangle=90
        )

        ax.axis("equal")
        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    else:
        st.info("No model usage data available.")


# =========================================================
# CONFIDENCE DISTRIBUTION
# =========================================================

st.divider()
st.subheader("Confidence Distribution")

confidence_data = filtered_df["confidence"].dropna()

if not confidence_data.empty:

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.hist(
        confidence_data,
        bins=10,
        edgecolor="white"
    )

    ax.set_xlabel("Confidence (%)")
    ax.set_ylabel("Frequency")
    ax.set_title("Prediction Confidence Distribution")
    ax.grid(axis="y", alpha=0.2)

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

else:
    st.info("No confidence values available.")


# =========================================================
# RECORD INSPECTION
# =========================================================

st.divider()
st.subheader("Inspect Individual Prediction")

record_options = filtered_df["id"].astype(str).tolist()

if record_options:

    selected_id = st.selectbox(
        "Select Prediction Record",
        record_options
    )

    selected_records = [
        record for record in history
        if str(record.get("id")) == selected_id
    ]

    if selected_records:

        selected_record = selected_records[0]

        st.json(selected_record)

else:
    st.info("No records available to inspect.")


# =========================================================
# EXPORT
# =========================================================

st.divider()
st.subheader("Export Prediction Records")

csv_data = filtered_df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    "Download Filtered Records (CSV)",
    data=csv_data,
    file_name="neurovision_prediction_history.csv",
    mime="text/csv",
    use_container_width=True
)

json_data = json.dumps(
    history,
    indent=4,
    default=str
)

st.download_button(
    "Download Complete History (JSON)",
    data=json_data,
    file_name="neurovision_prediction_history.json",
    mime="application/json",
    use_container_width=True
)


# =========================================================
# HISTORY MANAGEMENT
# =========================================================

st.divider()
st.subheader("History Management")

with st.expander("Delete Prediction History"):

    st.warning(
        "This action permanently deletes all locally stored "
        "prediction records."
    )

    confirmation = st.checkbox(
        "I confirm that I want to delete all prediction records."
    )

    if st.button(
        "Delete All History",
        type="primary",
        disabled=not confirmation
    ):

        save_history([])

        st.success("Prediction history deleted successfully.")

        st.rerun()


st.caption(
    "Storage: Local JSON | "
    "Records are stored on the machine running NeuroVision."
)
