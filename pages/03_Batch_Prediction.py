from theme import apply_theme

apply_theme()
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image, UnidentifiedImageError
from io import BytesIO

from theme import apply_theme

from utils import (
    load_cnn_model,
    load_resnet_model,
    predict_image,
    predict_batch,
    CLASSES
)

# =========================================================
# PAGE CONFIGURATION
# =========================================================

apply_theme()

st.title("Batch Prediction")
st.caption("MULTI-IMAGE INFERENCE | COMPUTER VISION ANALYTICS")

st.divider()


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
# INFERENCE CONFIGURATION
# =========================================================

st.subheader("Inference Configuration")

col1, col2 = st.columns(2)

with col1:
    model_choice = st.selectbox(
        "Select Deep Learning Model",
        ["ResNet50", "Custom CNN"]
    )

with col2:
    max_images = st.selectbox(
        "Maximum Images Per Batch",
        [5, 10, 20, 50]
    )

st.caption(
    "Each image is processed using the selected trained model. "
    "Batch inference uses smaller chunks to manage memory."
)

st.divider()


# =========================================================
# MULTIPLE IMAGE UPLOAD
# =========================================================

st.subheader("Upload MRI Dataset")

uploaded_files = st.file_uploader(
    "Upload multiple brain MRI images",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True,
    help="Upload multiple MRI images for batch inference."
)


# =========================================================
# IMAGE PREVIEW
# =========================================================

if uploaded_files:

    if len(uploaded_files) > max_images:

        st.warning(
            f"You uploaded {len(uploaded_files)} images. "
            f"Please upload a maximum of {max_images} images per batch."
        )

    else:

        st.success(
            f"{len(uploaded_files)} images selected."
        )

        with st.expander("Preview Uploaded Images"):

            preview_columns = st.columns(3)

            for index, uploaded_file in enumerate(uploaded_files):

                try:

                    image = Image.open(
                        BytesIO(uploaded_file.getvalue())
                    ).convert("RGB")

                    with preview_columns[index % 3]:

                        st.image(
                            image,
                            caption=uploaded_file.name,
                            use_container_width=True
                        )

                except (UnidentifiedImageError, OSError):

                    st.error(
                        f"Invalid image: {uploaded_file.name}"
                    )

        st.divider()

        # =================================================
        # BATCH INFERENCE
        # =================================================

        if st.button(
            "Run Batch Analysis",
            type="primary",
            use_container_width=True
        ):

            records = []
            failures = []
            valid_images = []

            progress_bar = st.progress(0)
            status_text = st.empty()

            try:

                # -----------------------------------------
                # LOAD MODEL
                # -----------------------------------------

                with st.spinner(
                    f"Preparing {model_choice} model..."
                ):

                    if model_choice == "Custom CNN":
                        model = get_cnn()
                    else:
                        model = get_resnet()

                # -----------------------------------------
                # IMAGE VALIDATION
                # -----------------------------------------

                total = len(uploaded_files)

                for index, uploaded_file in enumerate(uploaded_files):

                    try:

                        image_bytes = uploaded_file.getvalue()

                        if not image_bytes:
                            raise ValueError("Image file is empty.")

                        image = Image.open(
                            BytesIO(image_bytes)
                        )

                        image.load()

                        if image.width < 32 or image.height < 32:
                            raise ValueError(
                                "Image resolution is too small."
                            )

                        if image.width > 10000 or image.height > 10000:
                            raise ValueError(
                                "Image dimensions are too large."
                            )

                        width, height = image.size

                        image = image.convert("RGB")

                        valid_images.append({
                            "filename": uploaded_file.name,
                            "image": image,
                            "width": width,
                            "height": height
                        })

                    except Exception as error:

                        failures.append({
                            "Filename": uploaded_file.name,
                            "Error": str(error)
                        })

                    progress_bar.progress(
                        min(0.20, 0.20 * (index + 1) / total)
                    )

                    status_text.text(
                        f"Validating {index + 1} of {total} images"
                    )

                # -----------------------------------------
                # CHUNK-BASED BATCH INFERENCE
                # -----------------------------------------

                total_valid = len(valid_images)

                if total_valid == 0:

                    st.warning(
                        "No valid images available for prediction."
                    )

                else:

                    batch_size = 8

                    for start in range(
                        0,
                        total_valid,
                        batch_size
                    ):

                        chunk = valid_images[
                            start:start + batch_size
                        ]

                        chunk_images = [
                            item["image"] for item in chunk
                        ]

                        chunk_results = None

                        # ---------------------------------
                        # BATCH PREDICTION
                        # ---------------------------------

                        try:

                            chunk_results = predict_batch(
                                model,
                                chunk_images,
                                batch_size=batch_size
                            )

                        except Exception:

                            # If batch inference fails,
                            # attempt individual inference
                            # to preserve per-image results.

                            chunk_results = []

                            for image in chunk_images:

                                try:

                                    result = predict_image(
                                        model,
                                        image
                                    )

                                    chunk_results.append(result)

                                except Exception:

                                    chunk_results.append(None)

                        # ---------------------------------
                        # BUILD INDIVIDUAL RECORDS
                        # ---------------------------------

                        for item, result in zip(
                            chunk,
                            chunk_results
                        ):

                            if result is None:

                                failures.append({
                                    "Filename": item["filename"],
                                    "Error": "Individual inference failed."
                                })

                                continue

                            record = {
                                "Filename": item["filename"],
                                "Predicted Class": result["predicted_class"],
                                "Confidence (%)": round(
                                    result["confidence"], 2
                                ),
                                "Model": model_choice,
                                "Image Width": item["width"],
                                "Image Height": item["height"]
                            }

                            for class_name, probability in result[
                                "probabilities"
                            ].items():

                                record[
                                    f"{class_name.capitalize()} (%)"
                                ] = round(probability, 2)

                            records.append(record)

                        completed = min(
                            start + len(chunk),
                            total_valid
                        )

                        progress = (
                            0.20
                            + 0.80 * completed / total_valid
                        )

                        progress_bar.progress(
                            min(1.0, progress)
                        )

                        status_text.text(
                            f"Predicted {completed} of "
                            f"{total_valid} valid images"
                        )

                # -----------------------------------------
                # SAVE SESSION RESULTS
                # -----------------------------------------

                st.session_state["batch_records"] = records
                st.session_state["batch_failures"] = failures
                st.session_state["batch_model"] = model_choice

                status_text.text(
                    "Batch processing completed."
                )

                progress_bar.progress(1.0)

                if records:
                    st.success(
                        f"Successfully processed {len(records)} images."
                    )

            except Exception as error:

                st.error(
                    f"Batch processing failed: {error}"
                )


# =========================================================
# RESULTS
# =========================================================

records = st.session_state.get(
    "batch_records", []
)

failures = st.session_state.get(
    "batch_failures", []
)

saved_model = st.session_state.get(
    "batch_model"
)


if records and saved_model == model_choice:

    st.divider()

    st.header("Batch Analysis Results")

    df = pd.DataFrame(records)

    total_processed = len(records)
    total_failed = len(failures)

    average_confidence = df[
        "Confidence (%)"
    ].mean()

    # =====================================================
    # OVERVIEW METRICS
    # =====================================================

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric(
        "Successfully Processed",
        total_processed
    )

    metric2.metric(
        "Failed Images",
        total_failed
    )

    metric3.metric(
        "Average Confidence",
        f"{average_confidence:.2f}%"
    )

    # =====================================================
    # CLASS DISTRIBUTION
    # =====================================================

    st.subheader("Predicted Class Distribution")

    distribution = (
        df["Predicted Class"]
        .value_counts()
        .reindex(
            [name.lower() for name in CLASSES],
            fill_value=0
        )
    )

    chart_col, table_col = st.columns([1.2, 1])

    with chart_col:

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.bar(
            distribution.index.str.capitalize(),
            distribution.values
        )

        ax.set_title("MRI Prediction Distribution")
        ax.set_xlabel("Predicted Category")
        ax.set_ylabel("Number of Images")

        plt.xticks(rotation=15)
        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    with table_col:

        st.write("**Category-wise Counts**")

        distribution_df = pd.DataFrame({
            "Category": distribution.index.str.capitalize(),
            "Images": distribution.values
        })

        st.dataframe(
            distribution_df,
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    # =====================================================
    # PREDICTION RESULTS TABLE
    # =====================================================

    st.subheader("Individual Prediction Records")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    # =====================================================
    # CONFIDENCE ANALYTICS
    # =====================================================

    st.subheader("Confidence Analytics")

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.bar(
        df["Filename"],
        df["Confidence (%)"]
    )

    ax.set_title("Model Confidence Per Image")
    ax.set_ylabel("Confidence (%)")
    ax.set_ylim(0, 100)

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    # =====================================================
    # CSV EXPORT
    # =====================================================

    st.divider()

    st.subheader("Export Batch Report")

    csv_data = df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Prediction Report (CSV)",
        data=csv_data,
        file_name="neurovision_batch_predictions.csv",
        mime="text/csv",
        use_container_width=True
    )

    # =====================================================
    # FAILED IMAGE RECORDS
    # =====================================================

    if failures:

        st.subheader("Failed Image Records")

        st.dataframe(
            pd.DataFrame(failures),
            use_container_width=True,
            hide_index=True
        )

    st.warning(
        "These are model-generated predictions, not clinically validated "
        "diagnoses. Softmax confidence scores do not represent medical certainty."
    )


elif records and saved_model != model_choice:

    st.info(
        "The selected model differs from the previous batch. "
        "Run batch analysis again to generate updated results."
    )

else:

    st.info(
        "Upload MRI images and run batch analysis to generate "
        "prediction records and analytics."
    )
