
from ultralytics import YOLO
import cv2

# Step 1: Load YOLO model
model = YOLO("yolo11n.pt")

# Step 2: Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open webcam!")

else:
    print("Webcam started! Press Q to quit.")

    # Step 3: Read webcam frames
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Failed to capture image")
            break

        # Step 4: Detect objects
        results = model(frame)

        # Step 5: Draw bounding boxes
        output = results[0].plot()

        # Step 6: Display video
        cv2.imshow("Real-Time Object Detection", output)

        # Step 7: Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Step 8: Release webcam
    cap.release()
    cv2.destroyAllWindows()
