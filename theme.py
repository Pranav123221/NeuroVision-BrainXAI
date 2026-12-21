
import streamlit as st

COLORS = {
    "background": "#0B1120",
    "surface": "#111C30",
    "surface_light": "#18263D",
    "primary": "#3B82F6",
    "secondary": "#8B5CF6",
    "cyan": "#22D3EE",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#F43F5E",
    "text": "#F8FAFC",
    "muted": "#94A3B8",
    "border": "#263750"
}


def apply_theme():

    st.markdown(
        f"""
        <style>

        .stApp {{
            background: {COLORS["background"]};
            color: {COLORS["text"]};
        }}

        [data-testid="stSidebar"] {{
            background: #0F192B;
            border-right: 1px solid {COLORS["border"]};
        }}

        h1, h2, h3 {{
            color: {COLORS["text"]} !important;
        }}

        p, label {{
            color: #CBD5E1;
        }}

        div[data-testid="stMetric"] {{
            background: linear-gradient(
                135deg,
                #16243A,
                #1B2D49
            );
            border: 1px solid {COLORS["border"]};
            padding: 18px;
            border-radius: 14px;
        }}

        div[data-testid="stMetricValue"] {{
            color: {COLORS["cyan"]};
        }}

        div[data-testid="stMetricLabel"] {{
            color: #CBD5E1;
        }}

        div.stButton > button {{
            background: linear-gradient(
                90deg,
                {COLORS["primary"]},
                {COLORS["secondary"]}
            );
            color: white;
            border: none;
            border-radius: 10px;
            font-weight: 600;
            padding: 10px 18px;
        }}

        div.stButton > button:hover {{
            border: 1px solid {COLORS["cyan"]};
            color: white;
        }}

        div[data-testid="stFileUploader"] {{
            background: {COLORS["surface"]};
            border: 1px dashed {COLORS["primary"]};
            border-radius: 12px;
            padding: 12px;
        }}

        div[data-testid="stExpander"] {{
            background: {COLORS["surface"]};
            border: 1px solid {COLORS["border"]};
            border-radius: 12px;
        }}

        hr {{
            border-color: {COLORS["border"]};
        }}

        </style>
        """,
        unsafe_allow_html=True
    )
