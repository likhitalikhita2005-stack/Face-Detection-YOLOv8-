# pip install ultralytics

from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Enter image path
img_path = input("Enter image path: ")

# Run detection
results = model.predict(source=img_path, conf=0.25, save=False)

# Load image
img = cv2.imread(img_path)

if img is None:
    print("Image not found!")
    exit()

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Draw bounding boxes
for r in results:
    for box in r.boxes:
        x1, y1, x2, y2 = box.xyxy[0].int().tolist()
        cv2.rectangle(img_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)

plt.figure(figsize=(10, 10))
plt.imshow(img_rgb)
plt.axis("off")
plt.show()

print(f"Detected {len(results[0].boxes)} objects")