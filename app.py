
import os
import streamlit as st

from theme import apply_theme


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="NeuroVision | Brain MRI Research Platform",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_theme()






# =========================================================
# PROJECT PATHS
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

CNN_PATH = os.path.join(MODEL_DIR, "custom_cnn.keras")
RESNET_PATH = os.path.join(MODEL_DIR, "resnet50.keras")


# =========================================================
# SIDEBAR BRANDING
# =========================================================

with st.sidebar:

    st.markdown("""
    <div style="
        padding: 12px 4px 20px 4px;
        border-bottom: 1px solid #263750;
        margin-bottom: 18px;
    ">
        <div style="
            font-size: 27px;
            font-weight: 800;
            color: #22D3EE;
        ">
            🧠 NeuroVision
        </div>
        <div style="
            font-size: 11px;
            color: #94A3B8;
            letter-spacing: 1.5px;
            margin-top: 5px;
        ">
            DEEP LEARNING RESEARCH PLATFORM
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### System Status")

    cnn_status = os.path.exists(CNN_PATH)
    resnet_status = os.path.exists(RESNET_PATH)

    if cnn_status:
        st.success("Custom CNN · Available")
    else:
        st.error("Custom CNN · Missing")

    if resnet_status:
        st.success("ResNet50 · Available")
    else:
        st.error("ResNet50 · Missing")

    st.divider()

    st.caption("NEUROVISION RESEARCH")
    st.caption("Brain MRI · Four-Class Classification")
    st.caption("Educational / Research Prototype")


# =========================================================
# NAVIGATION
# =========================================================

pages = {

    "Overview": [
        st.Page(
            "pages/01_Dashboard.py",
            title="Dashboard",
            icon="📊",
            default=True
        ),

        st.Page(
            "pages/09_Analytics_Dashboard.py",
            title="Analytics Dashboard",
            icon="📉"
        )
    ],

    "Analysis": [
        st.Page(
            "pages/02_MRI_Analysis.py",
            title="MRI Analysis",
            icon="🧠"
        ),

        st.Page(
            "pages/03_Batch_Prediction.py",
            title="Batch Prediction",
            icon="📁"
        )
    ],

    "Explainability & Evaluation": [
        st.Page(
            "pages/04_Explainable_AI.py",
            title="Explainable AI",
            icon="🔍"
        ),

        st.Page(
            "pages/05_Model_Evaluation.py",
            title="Model Evaluation",
            icon="📈"
        )
    ],

    "Research Laboratory": [
        st.Page(
            "pages/06_Dataset_Explorer.py",
            title="Dataset Explorer",
            icon="🗂️"
        ),

        st.Page(
            "pages/07_Experiment_Lab.py",
            title="Experiment Lab",
            icon="🧪"
        )
    ],

    "Records": [
        st.Page(
            "pages/08_Prediction_History.py",
            title="Prediction History",
            icon="🕘"
        )
    ]
}


# =========================================================
# RUN APPLICATION
# =========================================================

navigation = st.navigation(
    pages,
    position="sidebar"
)

navigation.run()
