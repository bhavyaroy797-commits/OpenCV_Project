
from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt

# Step 1: Load segmentation model
model = YOLO("yolo11n-seg.pt")

# Step 2: Load image
image = cv2.imread("images/test.jpg")

if image is None:
    print("Image not found!")

else:
    # Step 3: Perform segmentation
    results = model(image)

    # Step 4: Generate segmentation output
    output = results[0].plot()

    # Step 5: Convert BGR to RGB
    output = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)

    # Step 6: Display result
    plt.imshow(output)
    plt.title("YOLO Image Segmentation")
    plt.axis("off")
    plt.show()

    print("Image segmentation completed!")

    # Step 7: Print detected objects
    for box in results[0].boxes:
        class_id = int(box.cls[0])
        print("Object:", model.names[class_id])
