
from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt

# Step 1: Load pretrained YOLO model
model = YOLO("yolo11n.pt")

# Step 2: Load image
image = cv2.imread("images/test.jpg")

if image is None:
    print("Image not found!")

else:
    # Step 3: Perform object detection
    results = model(image)

    # Step 4: Draw bounding boxes
    output = results[0].plot()

    # Step 5: Convert BGR to RGB
    output = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)

    # Step 6: Display result
    plt.imshow(output)
    plt.title("YOLO Object Detection")
    plt.axis("off")
    plt.show()

    # Step 7: Print detected objects
    for box in results[0].boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        print(
            "Object:", model.names[class_id],
            "| Confidence:", round(confidence * 100, 2), "%"
        )
