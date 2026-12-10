
import cv2
from ultralytics import YOLO

# Your working IP camera URL
RTSP_URL = "http://10.1.119.246:8080/stream.jpg"


# Load pretrained YOLO model
model = YOLO("yolo26n.pt")

# Connect to IP camera
camera = cv2.VideoCapture(RTSP_URL)

if not camera.isOpened():
    print("Cannot connect to IP camera.")
    exit()

print("YOLO + IP Camera started successfully!")

while True:

    # Capture video frame
    success, frame = camera.read()

    if not success:
        print("Cannot receive video frame.")
        break

    # Run YOLO detection
    results = model.predict(
        source=frame,
        conf=0.4,
        verbose=False
    )

    # Draw detection boxes
    annotated_frame = results[0].plot()

    # Display video
    cv2.imshow(
        "YOLO Object Detection - IP Camera",
        annotated_frame
    )

    # Press Q to stop
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release camera
camera.release()
cv2.destroyAllWindows()

print("YOLO camera detection stopped.")
