
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)
from tensorflow.keras.utils import load_img, img_to_array

# Step 1: Load pretrained model
model = MobileNetV2(weights="imagenet")

# Step 2: Load image
image_path = "images/test.jpg"

image = load_img(image_path, target_size=(224, 224))

# Step 3: Convert image to array
image_array = img_to_array(image)

# Step 4: Prepare image
image_array = np.expand_dims(image_array, axis=0)
image_array = preprocess_input(image_array)

# Step 5: Predict image class
predictions = model.predict(image_array)

# Step 6: Display top 3 predictions
results = decode_predictions(predictions, top=3)[0]

print("Image Classification Results:")

for result in results:
    print(
        "Class:", result[1],
        "| Confidence:", round(float(result[2]) * 100, 2), "%"
    )

# Step 7: Display original image
plt.imshow(load_img(image_path))
plt.title("Image Classification")
plt.axis("off")
plt.show()
