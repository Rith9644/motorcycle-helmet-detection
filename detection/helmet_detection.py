
import cv2
import time
from ultralytics import YOLO

# 1. Load our trained model
model = YOLO("models/helmet_v1.pt")

# 2. IP camera URL
CAMERA_URL = "http://192.168.1.24:8080/stream.mjpg"

# 3. Connect to IP camera
camera = cv2.VideoCapture(CAMERA_URL)

if not camera.isOpened():
    print("Cannot connect to IP camera.")
    camera.release()
    exit()

print("IP camera connected successfully!")
print("Helmet detection started!")

# 4. Initialize FPS
previous_time = time.perf_counter()
fps = 0.0

try:
    while True:

        # 5. Read video frame
        success, frame = camera.read()

        if not success:
            print("Cannot receive video frame.")
            break

        # 6. Perform AI detection
        results = model.predict(
            source=frame,
            conf=0.15,
            device="mps",
            imgsz=416,
            verbose=False
        )

        annotated_frame = frame.copy()

        # 7. Reset counters
        helmet_count = 0
        no_helmet_count = 0

        # 8. Process detections
        for box in results[0].boxes:

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            class_name = model.names[class_id]

            if class_name == "helmet":
                color = (0, 255, 0)
                helmet_count += 1

            elif class_name == "no_helmet":
                color = (0, 0, 255)
                no_helmet_count += 1

            else:
                continue

            label = f"{class_name} {confidence:.2f}"

            # Draw bounding box
            cv2.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            # Draw label
            cv2.putText(
                annotated_frame,
                label,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

        # 9. Calculate total detections
        total_count = helmet_count + no_helmet_count

        # 10. Calculate FPS
        current_time = time.perf_counter()
        elapsed_time = current_time - previous_time

        if elapsed_time > 0:
            current_fps = 1 / elapsed_time

            # Smooth FPS to reduce fluctuations
            if fps == 0:
                fps = current_fps
            else:
                fps = 0.9 * fps + 0.1 * current_fps

        previous_time = current_time

        # 11. Add a separate statistics panel
        annotated_frame = cv2.copyMakeBorder(
            annotated_frame,
            80, 0, 0, 0,
            cv2.BORDER_CONSTANT,
            value=(25, 25, 25)
        )

        # Helmet counter
        cv2.putText(
            annotated_frame,
            f"Helmet: {helmet_count}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1
        )

        # No helmet counter
        cv2.putText(
            annotated_frame,
            f"No Helmet: {no_helmet_count}",
            (10, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1
        )

        # Total counter
        cv2.putText(
            annotated_frame,
            f"Total: {total_count}",
            (180, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        # FPS display
        cv2.putText(
            annotated_frame,
            f"FPS: {fps:.1f}",
            (180, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1
        )

        # 12. Display live detection
        cv2.imshow("Helmet Detection", annotated_frame)

        # 13. Press Q to stop
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()

print("Detection stopped.")
