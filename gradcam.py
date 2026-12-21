
import numpy as np
import tensorflow as tf
import cv2

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Conv2D, BatchNormalization, Dropout

from utils import preprocess_image, CLASSES


def normalize_heatmap(heatmap):
    heatmap = np.maximum(heatmap, 0)
    maximum = np.max(heatmap)

    if maximum > 0:
        heatmap = heatmap / maximum

    return heatmap


def custom_cnn_gradcam(model, image_batch, class_index):

    conv_layer = next(
        (layer for layer in reversed(model.layers)
         if isinstance(layer, Conv2D)),
        None
    )

    if conv_layer is None:
        raise ValueError("Custom CNN convolution layer not found.")

    grad_model = Model(
        model.inputs,
        [conv_layer.output, model.output]
    )

    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(
            image_batch,
            training=False
        )

        score = predictions[:, class_index]

    gradients = tape.gradient(score, conv_outputs)

    if gradients is None:
        raise ValueError("Custom CNN gradients unavailable.")

    weights = tf.reduce_mean(gradients, axis=(1, 2))

    heatmap = tf.reduce_sum(
        conv_outputs * weights[:, None, None, :],
        axis=-1
    )

    return normalize_heatmap(heatmap[0].numpy())


def resnet_gradcam(model, image_batch, class_index):

    base_model = next(
        (layer for layer in model.layers
         if isinstance(layer, tf.keras.Model)),
        None
    )

    if base_model is None:
        raise ValueError("ResNet50 backbone not found.")

    base_index = model.layers.index(base_model)

    conv_layer = next(
        (layer for layer in reversed(base_model.layers)
         if isinstance(layer, Conv2D)),
        None
    )

    if conv_layer is None:
        raise ValueError("ResNet50 convolution layer not found.")

    feature_extractor = Model(
        base_model.input,
        [conv_layer.output, base_model.output]
    )

    preprocess_layer = model.layers[base_index - 1]

    with tf.GradientTape() as tape:

        preprocessed = preprocess_layer(image_batch * 255.0)

        conv_outputs, backbone_output = feature_extractor(
            preprocessed,
            training=False
        )

        predictions = backbone_output

        for layer in model.layers[base_index + 1:]:

            if isinstance(layer, (BatchNormalization, Dropout)):
                predictions = layer(predictions, training=False)
            else:
                predictions = layer(predictions)

        score = predictions[:, class_index]

    gradients = tape.gradient(score, conv_outputs)

    if gradients is None:
        raise ValueError("ResNet50 gradients unavailable.")

    weights = tf.reduce_mean(gradients, axis=(1, 2))

    heatmap = tf.reduce_sum(
        conv_outputs * weights[:, None, None, :],
        axis=-1
    )

    return normalize_heatmap(heatmap[0].numpy())


def create_gradcam(model, image, model_name):

    image_batch = preprocess_image(image)

    predictions = model.predict(image_batch, verbose=0)[0]
    predicted_index = int(np.argmax(predictions))

    if model_name == "Custom CNN":
        heatmap = custom_cnn_gradcam(
            model, image_batch, predicted_index
        )

    elif model_name == "ResNet50":
        heatmap = resnet_gradcam(
            model, image_batch, predicted_index
        )

    else:
        raise ValueError("Unsupported model architecture.")

    heatmap = cv2.resize(heatmap, (224, 224))

    heatmap_uint8 = np.uint8(255 * heatmap)

    colored_heatmap = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    original = image.convert("RGB").resize((224, 224))
    original_array = np.array(original)

    overlay = cv2.addWeighted(
        original_array,
        0.55,
        colored_heatmap,
        0.45,
        0
    )

    return {
        "original": original,
        "heatmap": colored_heatmap,
        "overlay": overlay,
        "predicted_class": CLASSES[predicted_index],
        "confidence": float(predictions[predicted_index]) * 100,
        "probabilities": {
            name: float(score) * 100
            for name, score in zip(CLASSES, predictions)
        }
    }
