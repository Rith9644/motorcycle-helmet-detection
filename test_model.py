from ultralytics import YOLO

model = YOLO("models/helmet_v1.pt")

print("Model loaded successfully!")
print("Classes:", model.names)