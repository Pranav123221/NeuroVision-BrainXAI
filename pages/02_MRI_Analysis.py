from theme import apply_theme

apply_theme()
import hashlib
import time
from datetime import datetime
from io import BytesIO

import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from PIL import Image, UnidentifiedImageError

from theme import apply_theme
from utils import (
    load_cnn_model,
    load_resnet_model,
    predict_image,
    profile_predict_image,
    CLASSES
)

# =========================================================
# PAGE INITIALIZATION
# =========================================================

apply_theme()

st.title("MRI Analysis")
st.caption("Deep Learning Inference | Brain MRI Classification")

st.markdown("""
<style>
.analysis-card {
    background: #111f33;
    border: 1px solid #263b57;
    border-radius: 14px;
    padding: 18px;
}
.small-label {
    color: #67e8f9;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# CACHED MODEL LOADERS
# =========================================================

@st.cache_resource(show_spinner=False)
def get_cnn():
    return load_cnn_model()


@st.cache_resource(show_spinner=False)
def get_resnet():
    return load_resnet_model()


# =========================================================
# CACHED IMAGE DECODING
# =========================================================

@st.cache_data(show_spinner=False)
def decode_image(image_bytes):

    image = Image.open(BytesIO(image_bytes))

    original_format = image.format or "Unknown"
    original_dimensions = image.size
    original_mode = image.mode

    image = image.convert("RGB")

    return (
        np.asarray(image),
        original_format,
        original_dimensions,
        original_mode
    )


# =========================================================
# MODEL SELECTION
# =========================================================

st.subheader("Inference Configuration")

col1, col2 = st.columns(2)

with col1:
    model_choice = st.selectbox(
        "Select Deep Learning Architecture",
        ["ResNet50", "Custom CNN"]
    )

with col2:
    st.selectbox(
        "Classification Task",
        ["Four-Class Brain MRI Classification"],
        disabled=True
    )

st.caption(
    "ResNet50 uses ImageNet-pretrained transfer learning. "
    "Custom CNN uses the project-trained convolutional architecture."
)

st.divider()


# =========================================================
# IMAGE UPLOAD
# =========================================================

st.subheader("MRI Image Input")

uploaded_file = st.file_uploader(
    "Upload a brain MRI image",
    type=["jpg", "jpeg", "png", "webp"],
    help="Supported formats: JPG, JPEG, PNG and WEBP."
)


# =========================================================
# EMPTY STATE
# =========================================================

if uploaded_file is None:

    st.info("Upload an MRI image to begin the analysis.")

    st.markdown("""
    **Analysis Pipeline**

    1. Image validation
    2. RGB conversion and resizing
    3. Deep learning inference
    4. Class probability calculation
    5. Result visualization
    """)

    for key in [
        "mri_result",
        "mri_image_hash",
        "mri_model",
        "mri_filename",
        "pending_history_record"
    ]:
        st.session_state.pop(key, None)

    st.stop()


# =========================================================
# IMAGE VALIDATION
# =========================================================

try:

    uploaded_bytes = uploaded_file.getvalue()

    image_hash = hashlib.sha256(
        uploaded_bytes
    ).hexdigest()

    if len(uploaded_bytes) == 0:
        raise ValueError("Uploaded image is empty.")

    image_array, original_format, original_dimensions, original_mode = (
        decode_image(uploaded_bytes)
    )

    if original_dimensions[0] < 32 or original_dimensions[1] < 32:
        raise ValueError(
            "Image resolution is too small for analysis."
        )

    if original_dimensions[0] > 10000 or original_dimensions[1] > 10000:
        raise ValueError(
            "Image dimensions exceed the allowed limit."
        )

    image = Image.fromarray(image_array)

    # =====================================================
    # CLEAR STALE RESULTS
    # =====================================================

    previous_hash = st.session_state.get("mri_image_hash")
    previous_model = st.session_state.get("mri_model")

    if (
        previous_hash != image_hash
        or previous_model != model_choice
    ):

        for key in [
            "mri_result",
            "mri_model",
            "mri_filename",
            "mri_image_hash",
            "pending_history_record"
        ]:
            st.session_state.pop(key, None)

    # =====================================================
    # IMAGE PREVIEW AND METADATA
    # =====================================================

    image_col, info_col = st.columns([1.2, 1])

    with image_col:

        st.markdown("#### Uploaded MRI")

        st.image(
            image,
            caption="Input Brain MRI",
            use_container_width=True
        )

    with info_col:

        st.markdown("#### Image Metadata")

        st.write("**Filename:**", uploaded_file.name)
        st.write("**Format:**", original_format)

        st.write(
            "**Dimensions:**",
            f"{original_dimensions[0]} × {original_dimensions[1]}"
        )

        st.write("**Color Mode:**", original_mode)

        st.write(
            "**File Size:**",
            f"{len(uploaded_bytes) / 1024:.2f} KB"
        )

        st.markdown("#### Preprocessing")

        st.write("Color conversion: RGB")
        st.write("Target resolution: 224 × 224")
        st.write("Pixel normalization: 0–1")

    st.divider()

    # =====================================================
    # MODEL INFERENCE
    # =====================================================

    if st.button(
        "Run MRI Analysis",
        type="primary",
        use_container_width=True
    ):

        try:

            load_start = time.perf_counter()

            with st.spinner(
                f"Preparing {model_choice} model..."
            ):

                if model_choice == "Custom CNN":
                    model = get_cnn()
                else:
                    model = get_resnet()

            model_load_time = (
                time.perf_counter() - load_start
            )

            inference_start = time.perf_counter()

            with st.spinner(
                f"Running {model_choice} inference..."
            ):

                result, preprocessing_time, model_forward_time = (
                 profile_predict_image(model, image)
                  )

                st.session_state["mri_preprocessing_time"] = preprocessing_time
            st.session_state["mri_model_forward_time"] = model_forward_time

            inference_time = (
                time.perf_counter() - inference_start
            )

            # Save prediction result

            st.session_state["mri_result"] = result
            st.session_state["mri_model"] = model_choice
            st.session_state["mri_filename"] = uploaded_file.name
            st.session_state["mri_image_hash"] = image_hash

            st.session_state["mri_load_time"] = model_load_time
            st.session_state["mri_inference_time"] = inference_time
            st.session_state["mri_preprocessing_time"] = preprocessing_time
            st.session_state["mri_model_forward_time"] = model_forward_time

            # =================================================
            # PREDICTION HISTORY RECORD
            # =================================================

            history_record = {
                "id": datetime.now().strftime(
                    "%Y%m%d%H%M%S%f"
                ),
                "timestamp": datetime.now().isoformat(
                    timespec="seconds"
                ),
                "filename": uploaded_file.name,
                "model": model_choice,
                "predicted_class": result["predicted_class"],
                "confidence": round(
                    float(result["confidence"]), 2
                ),
                "probabilities": result["probabilities"]
            }

            st.session_state[
                "pending_history_record"
            ] = history_record

            st.success(
                "MRI analysis completed successfully!"
            )

            st.rerun()

        except Exception as error:

            st.session_state.pop("mri_result", None)
            st.session_state.pop("pending_history_record", None)

            st.error(f"Inference failed: {error}")

    # =====================================================
    # DISPLAY RESULTS
    # =====================================================

    result = st.session_state.get("mri_result")

    saved_model = st.session_state.get("mri_model")
    saved_hash = st.session_state.get("mri_image_hash")

    if (
        result is not None
        and saved_model == model_choice
        and saved_hash == image_hash
    ):

        st.divider()
        st.header("Classification Results")

        predicted_class = result["predicted_class"]
        confidence = result["confidence"]

        metric1, metric2, metric3 = st.columns(3)

        metric1.metric(
            "Predicted Category",
            predicted_class.capitalize()
        )

        metric2.metric(
            "Model Confidence",
            f"{confidence:.2f}%"
        )

        metric3.metric(
            "Architecture",
            saved_model
        )

        # =================================================
        # PERFORMANCE INFORMATION
        # =================================================

        st.subheader("Inference Performance")

        performance_col1, performance_col2 = st.columns(2)

        performance_col1.metric(
            "Model Loading",
            f"{st.session_state.get('mri_load_time', 0):.3f} sec"
        )

        performance_col2.metric(
            "Inference Time",
            f"{st.session_state.get('mri_inference_time', 0):.3f} sec"
        )

        st.caption(
            "Model loading time may be much lower on subsequent runs "
            "because the model is cached."
        )

        st.divider()

        # =================================================
        # CLASS PROBABILITIES
        # =================================================

        st.subheader("Class-wise Probability Distribution")

        probabilities = result["probabilities"]

        probability_df = pd.DataFrame({
            "Class": list(probabilities.keys()),
            "Probability (%)": list(probabilities.values())
        })

        for class_name, probability in probabilities.items():

            st.write(
                f"**{class_name.capitalize()}** — "
                f"{probability:.2f}%"
            )

            st.progress(
                min(1.0, max(0.0, probability / 100))
            )

        # =================================================
        # PROBABILITY CHART
        # =================================================

        st.subheader("Probability Comparison")

        fig, ax = plt.subplots(figsize=(10, 4))

        ax.barh(
            probability_df["Class"].str.capitalize(),
            probability_df["Probability (%)"]
        )

        ax.set_xlabel("Predicted Probability (%)")
        ax.set_ylabel("MRI Classification Category")
        ax.set_xlim(0, 100)

        ax.set_title(
            f"{saved_model} — Classification Distribution"
        )

        ax.grid(axis="x", alpha=0.2)
        ax.invert_yaxis()

        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        # =================================================
        # TECHNICAL DETAILS
        # =================================================

        with st.expander("Technical Prediction Details"):

            st.write("**Selected Model:**", saved_model)

            st.write(
                "**Predicted Class Index:**",
                CLASSES.index(predicted_class)
            )

            st.write(
                "**Number of Output Classes:**",
                len(CLASSES)
            )

            st.write(
                "**Model Input Shape:**",
                "(1, 224, 224, 3)"
            )

            st.dataframe(
                probability_df,
                use_container_width=True,
                hide_index=True
            )

        st.success(
            "Prediction record prepared for Prediction History."
        )

        st.warning(
            "Research disclaimer: These are model-generated "
            "predictions and softmax scores, not clinically "
            "validated probabilities. They must not be used "
            "for diagnosis or treatment decisions."
        )

except (
    UnidentifiedImageError,
    OSError,
    ValueError
) as error:

    st.session_state.pop("mri_result", None)
    st.session_state.pop("pending_history_record", None)

    st.error(f"Invalid image: {error}")
