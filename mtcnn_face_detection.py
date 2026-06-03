# Install MTCNN
# pip install mtcnn

import cv2
import matplotlib.pyplot as plt
from mtcnn import MTCNN

# Enter image path
img_path = input("Enter image path: ")

# Load image
img = cv2.imread(img_path)

if img is None:
    print("Image not found!")
    exit()

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Initialize detector
detector = MTCNN()

# Detect faces
faces = detector.detect_faces(img_rgb)

# Draw bounding boxes
for face in faces:
    x, y, w, h = face['box']
    cv2.rectangle(img_rgb, (x, y), (x + w, y + h), (0, 255, 0), 2)

plt.figure(figsize=(10, 10))
plt.imshow(img_rgb)
plt.axis("off")
plt.show()

print(f"Detected {len(faces)} faces")