
from utils import load_cnn_model, load_resnet_model

print("Loading Custom CNN...")
cnn_model = load_cnn_model()
print("Custom CNN loaded successfully!")

print("\nLoading ResNet50...")
resnet_model = load_resnet_model()
print("ResNet50 loaded successfully!")

print("\nAll models loaded successfully!")

print("\nCNN input:", cnn_model.input_shape)
print("ResNet input:", resnet_model.input_shape)
