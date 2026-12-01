
import cv2

print("Starting camera...")

# Use macOS native camera interface
camera = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

# Set camera resolution
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not camera.isOpened():
    print("ERROR: Camera cannot be opened.")
    exit()

print("Camera opened successfully!")

while True:
    success, frame = camera.read()

    if not success or frame is None:
        print("ERROR: Cannot receive camera frames.")
        break

    # Mirror the camera image
    frame = cv2.flip(frame, 1)

    # Display the camera
    cv2.imshow("Motorcycle Helmet Detection - Camera Test", frame)

    key = cv2.waitKey(1)

    if key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("Camera stopped.")
