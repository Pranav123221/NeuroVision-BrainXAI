
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from theme import apply_theme


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="NeuroVision | Analytics Dashboard",
    page_icon="📊",
    layout="wide"
)

apply_theme()

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
HISTORY_FILE = RESULTS_DIR / "prediction_history.json"

BG_COLOR = "#111827"
CARD_COLOR = "#1E293B"
CYAN = "#22D3EE"
PURPLE = "#A78BFA"
TEXT_COLOR = "#E2E8F0"
MUTED_COLOR = "#94A3B8"


# =========================================================
# DATA FUNCTIONS
# =========================================================

def load_history():
    """Load prediction history from the local JSON file."""

    if not HISTORY_FILE.exists():
        return []

    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        if isinstance(data, list):
            return data

        return []

    except (json.JSONDecodeError, OSError):
        st.error("Unable to read prediction history.")
        return []


def save_history(history):
    """Save updated prediction history."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(HISTORY_FILE, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4, default=str)


def sync_pending_record(history):
    """Synchronize a pending prediction record without duplicates."""

    pending = st.session_state.get("pending_history_record")

    if not isinstance(pending, dict):
        return history

    pending_id = pending.get("id")

    if not pending_id:
        return history

    existing_ids = {
        str(record.get("id"))
        for record in history
        if isinstance(record, dict)
    }

    if str(pending_id) not in existing_ids:
        history.append(pending)
        save_history(history)

    st.session_state["pending_history_record"] = None

    return history


# =========================================================
# CHART STYLING
# =========================================================

def style_chart(fig, ax, title=None):
    """Apply consistent dark styling to Matplotlib charts."""

    fig.patch.set_facecolor(BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    ax.tick_params(colors=TEXT_COLOR)

    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.yaxis.label.set_color(TEXT_COLOR)

    if title:
        ax.set_title(
            title,
            color=TEXT_COLOR,
            fontsize=13,
            fontweight="bold",
            pad=15
        )

    for spine in ax.spines.values():
        spine.set_color("#334155")

    ax.grid(
        color="#334155",
        alpha=0.4,
        linestyle="--"
    )

    ax.set_axisbelow(True)

    fig.tight_layout()


def show_chart(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# =========================================================
# PAGE HEADER
# =========================================================

# =========================================================
# PAGE HEADER
# =========================================================

st.markdown(
    """
    <div style="padding: 10px 0 20px 0;">
        <p style="
            color: #22D3EE;
            font-size: 13px;
            font-weight: 700;
            letter-spacing: 2px;
            margin-bottom: 5px;
        ">
            NEUROVISION / INTELLIGENCE
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    "<h1 style='color:#F8FAFC; font-size:34px;'>"
    "Analytics Dashboard</h1>"
    "<p style='color:#94A3B8; font-size:15px;'>"
    "Prediction insights, model activity and confidence analytics."
    "</p>",
    unsafe_allow_html=True
)


# =========================================================
# LOAD AND PREPARE DATA
# =========================================================

history = load_history()
history = sync_pending_record(history)

if not history:
    st.info(
        "No prediction history available yet. "
        "Run an MRI prediction to populate this dashboard."
    )
    st.stop()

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

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce"
)

df["confidence"] = pd.to_numeric(
    df["confidence"],
    errors="coerce"
)

df["model"] = df["model"].fillna("Unknown")
df["predicted_class"] = df["predicted_class"].fillna("Unknown")
df["filename"] = df["filename"].fillna("Unknown")

df = df.dropna(subset=["timestamp", "confidence"])

if df.empty:
    st.warning(
        "Prediction history exists, but no valid timestamp and "
        "confidence records are available for analytics."
    )
    st.stop()


# =========================================================
# FILTERS
# =========================================================

st.markdown("### 🔎 Analytics Filters")

filter_col1, filter_col2, filter_col3 = st.columns(3)

with filter_col1:
    selected_models = st.multiselect(
        "Select Models",
        options=sorted(df["model"].unique()),
        default=sorted(df["model"].unique())
    )

with filter_col2:
    selected_classes = st.multiselect(
        "Select Predicted Classes",
        options=sorted(df["predicted_class"].unique()),
        default=sorted(df["predicted_class"].unique())
    )

with filter_col3:
    min_confidence = st.slider(
        "Minimum Confidence",
        min_value=0,
        max_value=100,
        value=0,
        step=5
    )

filtered_df = df[
    (df["model"].isin(selected_models))
    & (df["predicted_class"].isin(selected_classes))
    & (df["confidence"] >= min_confidence)
].copy()

st.divider()


# =========================================================
# KPI CARDS
# =========================================================

st.markdown("### 📈 Performance Overview")

total_predictions = len(df)
filtered_predictions = len(filtered_df)

average_confidence = (
    filtered_df["confidence"].mean()
    if not filtered_df.empty
    else 0
)

models_used = filtered_df["model"].nunique()

kpi_html = f"""
<style>
.kpi-card {{
    background: linear-gradient(135deg, #1E293B, #172033);
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 20px;
    min-height: 125px;
}}
.kpi-label {{
    color: #94A3B8;
    font-size: 13px;
    margin-bottom: 12px;
}}
.kpi-value {{
    color: #F8FAFC;
    font-size: 29px;
    font-weight: 700;
}}
.kpi-caption {{
    color: #22D3EE;
    font-size: 12px;
    margin-top: 7px;
}}
</style>

<div class="kpi-card">
    <div class="kpi-label">TOTAL PREDICTIONS</div>
    <div class="kpi-value">{total_predictions:,}</div>
    <div class="kpi-caption">All recorded predictions</div>
</div>
"""

kpi1, kpi2, kpi3, kpi4 = st.columns(4)

with kpi1:
    st.markdown(kpi_html, unsafe_allow_html=True)

with kpi2:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">FILTERED PREDICTIONS</div>
            <div class="kpi-value">{filtered_predictions:,}</div>
            <div class="kpi-caption">Based on selected filters</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with kpi3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">AVERAGE CONFIDENCE</div>
            <div class="kpi-value">{average_confidence:.2f}%</div>
            <div class="kpi-caption">Prediction confidence</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with kpi4:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">MODELS USED</div>
            <div class="kpi-value">{models_used}</div>
            <div class="kpi-caption">Distinct model names</div>
        </div>
        """,
        unsafe_allow_html=True
    )


st.divider()


# =========================================================
# CHART 1: CLASS DISTRIBUTION
# =========================================================

st.markdown("### 🧠 Prediction Distribution")

if not filtered_df.empty:

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        class_counts = filtered_df["predicted_class"].value_counts()

        fig, ax = plt.subplots(figsize=(7, 4))

        bars = ax.bar(
            class_counts.index,
            class_counts.values,
            color=[CYAN, PURPLE, "#38BDF8", "#818CF8"][:len(class_counts)],
            width=0.6
        )

        ax.set_ylabel("Number of Predictions")
        ax.tick_params(axis="x", rotation=15)

        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height,
                f"{int(height)}",
                ha="center",
                va="bottom",
                color=TEXT_COLOR
            )

        style_chart(fig, ax, "Class Distribution")
        show_chart(fig)

    # =====================================================
    # CHART 2: MODEL USAGE
    # =====================================================

    with chart_col2:
        model_counts = filtered_df["model"].value_counts()

        fig, ax = plt.subplots(figsize=(7, 4))

        wedges, texts, autotexts = ax.pie(
            model_counts.values,
            labels=model_counts.index,
            autopct="%1.1f%%",
            startangle=90,
            colors=[CYAN, PURPLE, "#38BDF8", "#818CF8"],
            wedgeprops={
                "width": 0.42,
                "edgecolor": BG_COLOR,
                "linewidth": 2
            },
            textprops={"color": TEXT_COLOR}
        )

        for text in autotexts:
            text.set_color(TEXT_COLOR)
            text.set_fontweight("bold")

        ax.set_title(
            "Model Usage",
            color=TEXT_COLOR,
            fontsize=13,
            fontweight="bold"
        )

        fig.patch.set_facecolor(BG_COLOR)
        show_chart(fig)

else:
    st.info("No records match the selected filters.")


st.divider()


# =========================================================
# CHART 3: PREDICTION ACTIVITY
# =========================================================

st.markdown("### 📅 Prediction Activity Timeline")

if not filtered_df.empty:

    daily_activity = (
        filtered_df
        .set_index("timestamp")
        .resample("D")
        .size()
    )

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(
        daily_activity.index,
        daily_activity.values,
        color=CYAN,
        linewidth=2.5,
        marker="o",
        markersize=5
    )

    ax.fill_between(
        daily_activity.index,
        daily_activity.values,
        color=CYAN,
        alpha=0.12
    )

    ax.set_ylabel("Predictions")
    ax.set_xlabel("Date")

    style_chart(fig, ax, "Daily Prediction Activity")
    fig.autofmt_xdate()

    show_chart(fig)


# =========================================================
# CHART 4: CONFIDENCE DISTRIBUTION
# =========================================================

st.markdown("### 🎯 Confidence Analytics")

if not filtered_df.empty:

    confidence_col1, confidence_col2 = st.columns(2)

    with confidence_col1:
        fig, ax = plt.subplots(figsize=(7, 4))

        ax.hist(
            filtered_df["confidence"],
            bins=10,
            color=PURPLE,
            edgecolor=BG_COLOR,
            alpha=0.9
        )

        ax.set_xlabel("Confidence (%)")
        ax.set_ylabel("Frequency")

        style_chart(fig, ax, "Confidence Distribution")
        show_chart(fig)

    # =====================================================
    # CHART 5: MODEL CONFIDENCE
    # =====================================================

    with confidence_col2:
        model_confidence = (
            filtered_df
            .groupby("model")["confidence"]
            .mean()
            .sort_values(ascending=False)
        )

        fig, ax = plt.subplots(figsize=(7, 4))

        bars = ax.bar(
            model_confidence.index,
            model_confidence.values,
            color=[CYAN, PURPLE, "#38BDF8", "#818CF8"][
                :len(model_confidence)
            ]
        )

        ax.set_ylabel("Average Confidence (%)")
        ax.tick_params(axis="x", rotation=15)

        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height,
                f"{height:.1f}%",
                ha="center",
                va="bottom",
                color=TEXT_COLOR
            )

        style_chart(fig, ax, "Average Confidence by Model")
        show_chart(fig)


st.divider()


# =========================================================
# RECENT PREDICTIONS
# =========================================================

st.markdown("### 🕒 Recent Prediction Activity")

recent_df = (
    filtered_df
    .sort_values("timestamp", ascending=False)
    .head(10)
    .copy()
)

display_columns = [
    "timestamp",
    "filename",
    "model",
    "predicted_class",
    "confidence"
]

recent_display = recent_df[display_columns].copy()

recent_display["timestamp"] = (
    recent_display["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
)

recent_display["confidence"] = (
    recent_display["confidence"].map(lambda value: f"{value:.2f}%")
)

st.dataframe(
    recent_display,
    use_container_width=True,
    hide_index=True
)


# =========================================================
# CLASS-WISE ANALYTICS
# =========================================================

st.markdown("### 📊 Class-wise Analytics")

if not filtered_df.empty:

    class_analytics = (
        filtered_df
        .groupby("predicted_class")
        .agg(
            Predictions=("id", "count"),
            Average_Confidence=("confidence", "mean"),
            Maximum_Confidence=("confidence", "max"),
            Minimum_Confidence=("confidence", "min")
        )
        .reset_index()
    )

    class_analytics = class_analytics.rename(
        columns={
            "predicted_class": "Predicted Class",
            "Average_Confidence": "Average Confidence (%)",
            "Maximum_Confidence": "Maximum Confidence (%)",
            "Minimum_Confidence": "Minimum Confidence (%)"
        }
    )

    st.dataframe(
        class_analytics.round(2),
        use_container_width=True,
        hide_index=True
    )


st.divider()


# =========================================================
# DATA EXPORT
# =========================================================

st.markdown("### 📥 Export Analytics")

export_col1, export_col2 = st.columns(2)

with export_col1:
    csv_data = filtered_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download Filtered CSV",
        data=csv_data,
        file_name="neurovision_analytics.csv",
        mime="text/csv",
        use_container_width=True
    )

with export_col2:
    json_data = json.dumps(
        history,
        indent=4,
        default=str
    )

    st.download_button(
        label="⬇️ Download Complete History JSON",
        data=json_data,
        file_name="neurovision_prediction_history.json",
        mime="application/json",
        use_container_width=True
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown(
    """
    <div style="
        text-align: center;
        color: #64748B;
        padding: 25px 0 10px 0;
        font-size: 12px;
    ">
        NEUROVISION · BRAIN MRI ANALYTICS PLATFORM
        <br>
        Confidence scores represent model confidence, not diagnostic accuracy.
    </div>
    """,
    unsafe_allow_html=True
)
