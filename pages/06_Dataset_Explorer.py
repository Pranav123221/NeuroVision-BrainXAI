from theme import apply_theme

apply_theme()
import hashlib
from pathlib import Path

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image, UnidentifiedImageError

from theme import apply_theme


# =========================================================
# INITIALIZATION
# =========================================================

apply_theme()

st.title("Dataset Explorer")
st.caption(
    "Dataset Auditing | Image Integrity | Class Distribution | Data Leakage"
)

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp"
}


# =========================================================
# DATASET SCANNER
# =========================================================

@st.cache_data(show_spinner=False)
def scan_dataset(dataset_path):

    root = Path(dataset_path)

    records = []

    if not root.exists() or not root.is_dir():
        return pd.DataFrame(), "Dataset directory does not exist."

    for split in ["Training", "Testing"]:

        split_path = root / split

        if not split_path.exists():
            continue

        for class_name in CLASSES:

            class_path = split_path / class_name

            if not class_path.exists():
                continue

            for image_path in class_path.rglob("*"):

                if not image_path.is_file():
                    continue

                if image_path.suffix.lower() not in VALID_EXTENSIONS:
                    continue

                record = {
                    "filename": image_path.name,
                    "path": str(image_path),
                    "split": split,
                    "class": class_name,
                    "extension": image_path.suffix.lower(),
                    "width": None,
                    "height": None,
                    "mode": None,
                    "file_size_kb": None,
                    "image_hash": None,
                    "status": "Valid",
                    "error": None
                }

                try:

                    record["file_size_kb"] = round(
                        image_path.stat().st_size / 1024,
                        2
                    )

                    # Exact file-content hash
                    hasher = hashlib.sha256()

                    with open(image_path, "rb") as file:
                        for chunk in iter(
                            lambda: file.read(1024 * 1024),
                            b""
                        ):
                            hasher.update(chunk)

                    record["image_hash"] = hasher.hexdigest()

                    # Verify image integrity
                    with Image.open(image_path) as img:

                        record["width"] = img.width
                        record["height"] = img.height
                        record["mode"] = img.mode

                        img.verify()

                except (
                    UnidentifiedImageError,
                    OSError,
                    ValueError
                ) as error:

                    record["status"] = "Corrupt"
                    record["error"] = str(error)

                records.append(record)

    dataframe = pd.DataFrame(records)

    if dataframe.empty:
        return dataframe, (
            "No supported images found. "
            "Check the dataset folder structure."
        )

    return dataframe, None


# =========================================================
# DATASET PATH CONFIGURATION
# =========================================================

st.subheader("Dataset Configuration")

st.info(
    "Select the local dataset root directory containing "
    "'Training' and 'Testing' folders."
)

dataset_path = st.text_input(
    "Dataset Root Directory",
    placeholder=r"E:\Brain_Tumor_MRI_Dataset"
)

scan_col1, scan_col2 = st.columns([1, 4])

with scan_col1:
    scan_button = st.button(
        "Scan Dataset",
        type="primary",
        use_container_width=True
    )

with scan_col2:
    if st.button("Refresh Scan Cache"):
        scan_dataset.clear()
        st.rerun()


# =========================================================
# SCAN EXECUTION
# =========================================================

if scan_button:

    if not dataset_path.strip():

        st.error("Please enter your dataset directory.")

    else:

        with st.spinner(
            "Scanning dataset files and checking image integrity..."
        ):

            dataframe, scan_error = scan_dataset(
                dataset_path.strip()
            )

            if scan_error:

                st.error(scan_error)

                st.session_state.pop(
                    "dataset_scan",
                    None
                )

            else:

                st.session_state["dataset_scan"] = dataframe
                st.session_state["dataset_path"] = dataset_path.strip()

                st.success(
                    f"Dataset scan completed: {len(dataframe)} images inspected."
                )


# =========================================================
# DISPLAY SCANNED DATASET
# =========================================================

if "dataset_scan" not in st.session_state:

    st.warning(
        "Dataset has not been scanned yet. "
        "Enter the dataset path and click Scan Dataset."
    )

    st.markdown("""
    **Expected folder structure**

    ```text
    Brain_Tumor_MRI_Dataset/
    |
    ├── Training/
    |   ├── glioma/
    |   ├── meningioma/
    |   ├── notumor/
    |   └── pituitary/
    |
    └── Testing/
        ├── glioma/
        ├── meningioma/
        ├── notumor/
        └── pituitary/
    ```
    """)

    st.stop()


df = st.session_state["dataset_scan"].copy()


# =========================================================
# DATASET OVERVIEW
# =========================================================

st.divider()
st.subheader("Dataset Overview")

total_images = len(df)

valid_images = int(
    (df["status"] == "Valid").sum()
)

corrupt_images = int(
    (df["status"] == "Corrupt").sum()
)

total_size = df["file_size_kb"].fillna(0).sum() / 1024

metric1, metric2, metric3, metric4 = st.columns(4)

metric1.metric(
    "Total Images",
    f"{total_images:,}"
)

metric2.metric(
    "Valid Images",
    f"{valid_images:,}"
)

metric3.metric(
    "Corrupted Images",
    f"{corrupt_images:,}"
)

metric4.metric(
    "Dataset Size",
    f"{total_size:.2f} MB"
)


# =========================================================
# CLASS DISTRIBUTION
# =========================================================

st.divider()
st.subheader("Class Distribution Analysis")

valid_df = df[df["status"] == "Valid"].copy()

class_distribution = (
    valid_df.groupby(["split", "class"])
    .size()
    .unstack(fill_value=0)
    .reindex(
        index=["Training", "Testing"],
        columns=CLASSES,
        fill_value=0
    )
)

distribution_col1, distribution_col2 = st.columns(2)

with distribution_col1:

    st.markdown("#### Class Distribution Table")

    st.dataframe(
        class_distribution,
        use_container_width=True
    )

with distribution_col2:

    st.markdown("#### Training vs Testing")

    fig, ax = plt.subplots(figsize=(8, 5))

    class_distribution.T.plot(
        kind="bar",
        ax=ax
    )

    ax.set_xlabel("MRI Class")
    ax.set_ylabel("Image Count")
    ax.set_title("Split-wise Class Distribution")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.2)

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


# =========================================================
# CLASS IMBALANCE ANALYSIS
# =========================================================

st.divider()
st.subheader("Class Imbalance Analysis")

training_counts = (
    valid_df[valid_df["split"] == "Training"]["class"]
    .value_counts()
    .reindex(CLASSES, fill_value=0)
)

if training_counts.sum() > 0:

    percentages = (
        training_counts / training_counts.sum()
    ) * 100

    imbalance_df = pd.DataFrame({
        "Class": CLASSES,
        "Image Count": training_counts.values,
        "Dataset Share (%)": percentages.values
    })

    max_count = training_counts.max()
    min_count = training_counts.min()

    imbalance_ratio = (
        max_count / min_count
        if min_count > 0
        else None
    )

    col1, col2 = st.columns(2)

    with col1:

        st.dataframe(
            imbalance_df,
            use_container_width=True,
            hide_index=True
        )

    with col2:

        fig, ax = plt.subplots(figsize=(7, 4))

        ax.bar(
            imbalance_df["Class"],
            imbalance_df["Dataset Share (%)"]
        )

        ax.set_ylabel("Dataset Share (%)")
        ax.set_title("Training Class Proportions")
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.2)

        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    if imbalance_ratio is not None:

        st.metric(
            "Largest-to-Smallest Class Ratio",
            f"{imbalance_ratio:.2f}:1"
        )

        if imbalance_ratio > 2:
            st.warning(
                "The training data shows class imbalance. "
                "Consider class weights or carefully designed "
                "augmentation after examining the distribution."
            )
        else:
            st.success(
                "No severe class imbalance detected using "
                "the 2:1 screening threshold."
            )

else:

    st.warning("No valid training images available.")


# =========================================================
# IMAGE DIMENSION ANALYSIS
# =========================================================

st.divider()
st.subheader("Image Resolution Analysis")

if not valid_df.empty:

    dimension_df = valid_df.dropna(
        subset=["width", "height"]
    ).copy()

    if not dimension_df.empty:

        dimension_df["resolution"] = (
            dimension_df["width"].astype(int).astype(str)
            + " × "
            + dimension_df["height"].astype(int).astype(str)
        )

        resolution_counts = (
            dimension_df["resolution"]
            .value_counts()
            .head(15)
        )

        fig, ax = plt.subplots(figsize=(10, 5))

        ax.barh(
            resolution_counts.index[::-1],
            resolution_counts.values[::-1]
        )

        ax.set_xlabel("Number of Images")
        ax.set_ylabel("Resolution")
        ax.set_title("Most Common Image Resolutions")
        ax.grid(axis="x", alpha=0.2)

        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        dimension_col1, dimension_col2, dimension_col3 = st.columns(3)

        dimension_col1.metric(
            "Average Width",
            f"{dimension_df['width'].mean():.0f}px"
        )

        dimension_col2.metric(
            "Average Height",
            f"{dimension_df['height'].mean():.0f}px"
        )

        dimension_col3.metric(
            "Unique Resolutions",
            dimension_df["resolution"].nunique()
        )


# =========================================================
# IMAGE FORMAT ANALYSIS
# =========================================================

st.divider()
st.subheader("Image Format Analysis")

format_counts = valid_df["extension"].value_counts()

if not format_counts.empty:

    format_col1, format_col2 = st.columns(2)

    with format_col1:

        st.dataframe(
            format_counts.rename("Image Count"),
            use_container_width=True
        )

    with format_col2:

        fig, ax = plt.subplots(figsize=(6, 4))

        ax.pie(
            format_counts.values,
            labels=format_counts.index,
            autopct="%1.1f%%",
            startangle=90
        )

        ax.axis("equal")

        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)


# =========================================================
# EXACT DUPLICATE DETECTION
# =========================================================

st.divider()
st.subheader("Duplicate Image & Data Leakage Audit")

hash_df = valid_df.dropna(
    subset=["image_hash"]
).copy()

duplicate_groups = (
    hash_df.groupby("image_hash")
    .filter(lambda group: len(group) > 1)
)

if duplicate_groups.empty:

    st.success(
        "No exact duplicate image files were detected."
    )

else:

    duplicate_hashes = (
        duplicate_groups["image_hash"].nunique()
    )

    st.warning(
        f"Detected {duplicate_hashes} groups of exact duplicate images."
    )

    st.markdown("#### Duplicate Image Records")

    st.dataframe(
        duplicate_groups[
            [
                "filename",
                "split",
                "class",
                "image_hash",
                "path"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

    # Check exact image content appearing in both splits
    split_counts = (
        duplicate_groups.groupby("image_hash")["split"]
        .nunique()
    )

    cross_split_hashes = split_counts[
        split_counts > 1
    ].index

    cross_split_df = duplicate_groups[
        duplicate_groups["image_hash"].isin(
            cross_split_hashes
        )
    ]

    if not cross_split_df.empty:

        st.error(
            f"Potential train-test leakage: "
            f"{len(cross_split_hashes)} exact duplicate groups "
            "appear across Training and Testing."
        )

        st.dataframe(
            cross_split_df[
                [
                    "filename",
                    "split",
                    "class",
                    "path"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.success(
            "No exact duplicate groups were found across "
            "Training and Testing."
        )

st.caption(
    "Duplicate detection uses SHA-256 file-content hashes. "
    "It detects exact file duplicates, not visually similar images."
)


# =========================================================
# CORRUPTED IMAGE REPORT
# =========================================================

st.divider()
st.subheader("Image Integrity Report")

corrupt_df = df[
    df["status"] == "Corrupt"
]

if corrupt_df.empty:

    st.success("All scanned image files passed the integrity check.")

else:

    st.error(
        f"{len(corrupt_df)} corrupted or unreadable image files detected."
    )

    st.dataframe(
        corrupt_df[
            [
                "filename",
                "split",
                "class",
                "path",
                "error"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# PIXEL INTENSITY ANALYSIS
# =========================================================

st.divider()
st.subheader("Pixel Intensity Analysis")

valid_paths = valid_df["path"].tolist()

if valid_paths:

    sample_count = min(6, len(valid_paths))

    sample_paths = st.multiselect(
        "Select images for pixel intensity analysis",
        valid_paths,
        default=valid_paths[:sample_count],
        max_selections=6
    )

    if sample_paths:

        fig, ax = plt.subplots(figsize=(10, 5))

        for path in sample_paths:

            try:

                with Image.open(path) as img:
                    grayscale = img.convert("L")
                    pixels = list(grayscale.getdata())

                ax.hist(
                    pixels,
                    bins=50,
                    alpha=0.35,
                    label=Path(path).name[:20]
                )

            except OSError:
                continue

        ax.set_xlabel("Pixel Intensity (0–255)")
        ax.set_ylabel("Frequency")
        ax.set_title("Grayscale Pixel Intensity Distribution")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)

        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)


# =========================================================
# IMAGE SAMPLE EXPLORER
# =========================================================

st.divider()
st.subheader("MRI Image Sample Explorer")

sample_class = st.selectbox(
    "Select MRI Category",
    CLASSES
)

sample_split = st.selectbox(
    "Select Dataset Split",
    ["Training", "Testing"]
)

samples = valid_df[
    (valid_df["class"] == sample_class)
    & (valid_df["split"] == sample_split)
]

if not samples.empty:

    sample_number = st.slider(
        "Number of images to display",
        min_value=1,
        max_value=min(12, len(samples)),
        value=min(6, len(samples))
    )

    selected_samples = samples.head(sample_number)

    columns = st.columns(3)

    for index, (_, row) in enumerate(
        selected_samples.iterrows()
    ):

        try:

            with Image.open(row["path"]) as img:

                with columns[index % 3]:

                    st.image(
                        img.copy(),
                        caption=(
                            f"{row['class'].capitalize()} | "
                            f"{row['width']} × {row['height']}"
                        ),
                        use_container_width=True
                    )

        except OSError:
            continue

else:

    st.info("No images found for this class and split.")


# =========================================================
# EXPORT DATASET AUDIT
# =========================================================

st.divider()
st.subheader("Export Dataset Audit")

csv_data = df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    "Download Complete Dataset Audit (CSV)",
    data=csv_data,
    file_name="neurovision_dataset_audit.csv",
    mime="text/csv",
    use_container_width=True
)

st.caption(
    "NeuroVision Dataset Explorer | "
    "SHA-256 Integrity Audit | Research Use Only"
)
