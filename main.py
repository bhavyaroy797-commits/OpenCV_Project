
import cv2
import matplotlib.pyplot as plt

# Step 1: Load image
image = cv2.imread("images/test.jpg")

if image is None:
    print("Image not found!")

else:
    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Step 2: Resize image
    resized = cv2.resize(image, (300, 300))

    # Step 3: Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Step 4: Apply blur
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Step 5: Detect edges
    edges = cv2.Canny(blurred, 100, 200)

    # Step 6: Display all results
    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.imshow(image)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.imshow(resized)
    plt.title("Resized Image")
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.imshow(gray, cmap="gray")
    plt.title("Grayscale Image")
    plt.axis("off")

    plt.subplot(2, 2, 4)
    plt.imshow(edges, cmap="gray")
    plt.title("Edge Detection")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    print("Image processing completed successfully!")
