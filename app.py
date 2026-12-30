
import streamlit as st
import numpy as np
import cv2

from PIL import Image
from ultralytics import YOLO

from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)
from tensorflow.keras.utils import img_to_array


# Application title
st.title("AI Image Analyzer")
st.write("Upload an image and explore Computer Vision using AI.")


# Upload image
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    # Read uploaded image
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Select Computer Vision task
    task = st.selectbox(
        "Choose a task",
        [
            "Image Classification",
            "Object Detection",
            "Image Segmentation"
        ]
    )

    if st.button("Analyze Image"):

        # Convert image to NumPy array
        image_array = np.array(image)

        # --------------------------------
        # IMAGE CLASSIFICATION
        # --------------------------------
        if task == "Image Classification":

            st.subheader("Image Classification")

            with st.spinner("Classifying image..."):

                model = MobileNetV2(weights="imagenet")

                resized_image = image.resize((224, 224))
                array = img_to_array(resized_image)

                array = np.expand_dims(array, axis=0)
                array = preprocess_input(array)

                predictions = model.predict(array, verbose=0)

                results = decode_predictions(
                    predictions, top=3
                )[0]

                for result in results:
                    st.write(
                        f"**{result[1]}** - "
                        f"{result[2] * 100:.2f}% confidence"
                    )

        # --------------------------------
        # OBJECT DETECTION
        # --------------------------------
        elif task == "Object Detection":

            st.subheader("Object Detection")

            with st.spinner("Detecting objects..."):

                model = YOLO("yolo11n.pt")

                image_bgr = cv2.cvtColor(
                    image_array, cv2.COLOR_RGB2BGR
                )

                results = model(image_bgr)

                output = results[0].plot()
                output = cv2.cvtColor(
                    output, cv2.COLOR_BGR2RGB
                )

                st.image(
                    output,
                    caption="Detected Objects",
                    use_container_width=True
                )

                for box in results[0].boxes:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])

                    st.write(
                        f"**{model.names[class_id]}** - "
                        f"{confidence * 100:.2f}% confidence"
                    )

        # --------------------------------
        # IMAGE SEGMENTATION
        # --------------------------------
        elif task == "Image Segmentation":

            st.subheader("Image Segmentation")

            with st.spinner("Performing segmentation..."):

                model = YOLO("yolo11n-seg.pt")

                image_bgr = cv2.cvtColor(
                    image_array, cv2.COLOR_RGB2BGR
                )

                results = model(image_bgr)

                output = results[0].plot()
                output = cv2.cvtColor(
                    output, cv2.COLOR_BGR2RGB
                )

                st.image(
                    output,
                    caption="Segmentation Result",
                    use_container_width=True
                )

                st.success("Image segmentation completed!")

