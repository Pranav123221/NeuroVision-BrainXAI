from theme import apply_theme

apply_theme()
import streamlit as st
import numpy as np

from PIL import Image, UnidentifiedImageError
from io import BytesIO

from utils import load_cnn_model, load_resnet_model
from gradcam import create_gradcam


st.title("Explainable AI Laboratory")
st.caption("GRAD-CAM | VISUAL MODEL INTERPRETABILITY")

st.divider()


@st.cache_resource
def get_cnn():
    return load_cnn_model()


@st.cache_resource
def get_resnet():
    return load_resnet_model()


with st.expander("Understanding Grad-CAM"):

    st.write("""
    Gradient-weighted Class Activation Mapping (Grad-CAM)
    uses gradients flowing into convolutional layers to generate
    visual heatmaps.

    It helps visualize which image regions influenced
    the model prediction.
    """)


st.subheader("Model Configuration")

model_choice = st.selectbox(
    "Select Model Architecture",
    ["ResNet50", "Custom CNN"]
)

st.divider()

st.subheader("MRI Image Input")

uploaded_file = st.file_uploader(
    "Upload Brain MRI Image",
    type=["jpg", "jpeg", "png", "webp"],
    key="gradcam_upload"
)


if uploaded_file is None:

    st.info("Upload an MRI image to generate Grad-CAM.")

else:

    try:

        image = Image.open(uploaded_file)

        if image.width < 32 or image.height < 32:
            raise ValueError("Image resolution is too small.")

        if image.width > 10000 or image.height > 10000:
            raise ValueError("Image dimensions are too large.")

        image = image.convert("RGB")

        st.image(
            image,
            caption="Original MRI Input",
            width=350
        )

        if st.button(
            "Generate Grad-CAM Explanation",
            type="primary",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Generating explainability visualization..."
                ):

                    if model_choice == "Custom CNN":
                        model = get_cnn()
                    else:
                        model = get_resnet()

                    result = create_gradcam(
                        model,
                        image,
                        model_choice
                    )

                    st.session_state["gradcam_result"] = result
                    st.session_state["gradcam_model"] = model_choice
                    st.session_state["gradcam_filename"] = uploaded_file.name

            except Exception as error:

                st.session_state.pop("gradcam_result", None)
                st.error(f"Grad-CAM failed: {error}")

        result = st.session_state.get("gradcam_result")

        if (
            result is not None
            and st.session_state.get("gradcam_model") == model_choice
            and st.session_state.get("gradcam_filename") == uploaded_file.name
        ):

            st.divider()

            st.header("Explainability Results")

            col1, col2 = st.columns(2)

            col1.metric(
                "Predicted Category",
                result["predicted_class"].capitalize()
            )

            col2.metric(
                "Model Confidence",
                f'{result["confidence"]:.2f}%'
            )

            st.divider()

            st.subheader("Grad-CAM Visualization")

            view1, view2, view3 = st.columns(3)

            with view1:
                st.image(
                    result["original"],
                    caption="Original MRI",
                    use_container_width=True
                )

            with view2:
                st.image(
                    result["heatmap"],
                    caption="Grad-CAM Heatmap",
                    use_container_width=True
                )

            with view3:
                st.image(
                    result["overlay"],
                    caption="Heatmap Overlay",
                    use_container_width=True
                )

            st.divider()

            st.subheader("Class-wise Probabilities")

            for name, probability in result["probabilities"].items():

                st.write(
                    f"**{name.capitalize()} — {probability:.2f}%**"
                )

                st.progress(
                    min(1.0, max(0.0, probability / 100))
                )

            buffer = BytesIO()

            Image.fromarray(
                result["overlay"]
            ).save(buffer, format="PNG")

            st.download_button(
                "Download Grad-CAM Overlay",
                data=buffer.getvalue(),
                file_name="neurovision_gradcam_overlay.png",
                mime="image/png",
                use_container_width=True
            )

            st.warning(
                "Grad-CAM visualizes model sensitivity. It does not "
                "prove the presence or location of a tumor. "
                "This research prototype is not clinically validated."
            )

    except (UnidentifiedImageError, OSError, ValueError) as error:

        st.error(f"Invalid image: {error}")
