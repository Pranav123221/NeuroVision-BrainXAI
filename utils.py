
import os
import numpy as np
import tensorflow as tf

from PIL import Image

# =========================================================
# CPU CONFIGURATION
# =========================================================

CPU_THREADS = max(1, min(2, os.cpu_count() or 2))

try:
    tf.config.threading.set_intra_op_parallelism_threads(
        CPU_THREADS
    )
    tf.config.threading.set_inter_op_parallelism_threads(1)
except RuntimeError:
    # TensorFlow runtime may already be initialized.
    pass


# =========================================================
# PROJECT CONFIGURATION
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

IMAGE_SIZE = (224, 224)

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

CNN_PATH = os.path.join(MODEL_DIR, "custom_cnn.keras")
RESNET_PATH = os.path.join(MODEL_DIR, "resnet50.keras")


# =========================================================
# DEVICE INFORMATION
# =========================================================

def get_device_info():

    gpus = tf.config.list_physical_devices("GPU")

    return {
        "device": "GPU" if gpus else "CPU",
        "gpu_count": len(gpus),
        "tensorflow_version": tf.__version__
    }


# =========================================================
# MODEL LOADING
# =========================================================

def load_cnn_model():

    if not os.path.exists(CNN_PATH):
        raise FileNotFoundError(
            f"CNN model not found: {CNN_PATH}"
        )

    return tf.keras.models.load_model(
        CNN_PATH,
        compile=False
    )


def load_resnet_model():

    if not os.path.exists(RESNET_PATH):
        raise FileNotFoundError(
            f"ResNet50 model not found: {RESNET_PATH}"
        )

    from tensorflow.keras.applications.resnet50 import preprocess_input

    return tf.keras.models.load_model(
        RESNET_PATH,
        custom_objects={
            "preprocess_input": preprocess_input
        },
        compile=False
    )


# =========================================================
# IMAGE PREPROCESSING
# =========================================================

def preprocess_image(image):

    if not isinstance(image, Image.Image):
        raise TypeError("Input must be a PIL Image.")

    image = image.convert("RGB")

    image = image.resize(
        IMAGE_SIZE,
        Image.Resampling.BILINEAR
    )

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_array /= 255.0

    return np.expand_dims(
        image_array,
        axis=0
    )


# =========================================================
# OPTIMIZED BATCH PREPROCESSING
# =========================================================

def preprocess_batch(images):

    if not images:
        raise ValueError("No valid images provided.")

    processed_images = []

    for image in images:

        if not isinstance(image, Image.Image):
            raise TypeError("Input must be a PIL Image.")

        image = image.convert("RGB")

        image = image.resize(
            IMAGE_SIZE,
            Image.Resampling.BILINEAR
        )

        processed_images.append(
            np.asarray(image, dtype=np.float32)
        )

    image_array = np.stack(
        processed_images,
        axis=0
    )

    image_array /= 255.0

    return image_array


# =========================================================
# PREDICTION FORMATTING
# =========================================================

def format_prediction(predictions):

    predictions = np.asarray(
        predictions,
        dtype=np.float32
    )

    if predictions.ndim != 1 or len(predictions) != len(CLASSES):
        raise ValueError(
            "Model output must contain four class probabilities."
        )

    if not np.all(np.isfinite(predictions)):
        raise ValueError("Model returned invalid predictions.")

    predicted_index = int(np.argmax(predictions))

    probabilities = {
        class_name: float(probability) * 100
        for class_name, probability in zip(
            CLASSES,
            predictions
        )
    }

    return {
        "predicted_class": CLASSES[predicted_index],
        "confidence": float(predictions[predicted_index]) * 100,
        "probabilities": probabilities
    }


# =========================================================
# SINGLE IMAGE INFERENCE
# =========================================================

def predict_image(model, image):

    image_array = preprocess_image(image)

    image_tensor = tf.convert_to_tensor(
        image_array,
        dtype=tf.float32
    )

    predictions = model(
        image_tensor,
        training=False
    )

    predictions = predictions.numpy()[0]

    return format_prediction(predictions)


# =========================================================
# BATCH INFERENCE
# =========================================================

def predict_batch(model, images, batch_size=8):

    if batch_size < 1:
        raise ValueError("Batch size must be positive.")

    image_array = preprocess_batch(images)

    all_predictions = []

    for start in range(0, len(image_array), batch_size):

        batch = image_array[
            start:start + batch_size
        ]

        batch_tensor = tf.convert_to_tensor(
            batch,
            dtype=tf.float32
        )

        predictions = model(
            batch_tensor,
            training=False
        )

        all_predictions.extend(
            predictions.numpy()
        )

    return [
        format_prediction(prediction)
        for prediction in all_predictions
    ]


import time

def profile_predict_image(model, image):

    start = time.perf_counter()
    image_array = preprocess_image(image)
    preprocessing_time = time.perf_counter() - start

    start = time.perf_counter()

    predictions = model(
        tf.convert_to_tensor(image_array),
        training=False
    )

    predictions = predictions.numpy()[0]
    inference_time = time.perf_counter() - start

    result = format_prediction(predictions)

    return result, preprocessing_time, inference_time