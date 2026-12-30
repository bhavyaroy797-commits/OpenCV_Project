
import cv2

# Step 1: Load face detection model
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Step 2: Load image
image = cv2.imread("images/test.jpeg")

if image is None:
    print("Image not found!")

else:
    # Step 3: Convert image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Step 4: Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    # Step 5: Draw rectangles around faces
    for (x, y, w, h) in faces:
        cv2.rectangle(
            image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

    # Step 6: Display result
    cv2.imshow("Face Detection", image)

    print("Number of faces detected:", len(faces))

    cv2.waitKey(0)
    cv2.destroyAllWindows()
