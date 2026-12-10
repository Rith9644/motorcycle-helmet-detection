import cv2

# Replace this with your actual camera RTSP URL
RTSP_URL = "http://10.1.119.246:8080/stream.jpg"

# Connect to IP camera
camera = cv2.VideoCapture(RTSP_URL)

if not camera.isOpened():
    print("Cannot connect to IP camera.")
    exit()

print("IP Camera connected successfully!")

while True:
    success, frame = camera.read()

    if not success:
        print("Cannot receive video frame.")
        break

    cv2.imshow("IP Camera Live Feed", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("Camera disconnected.")
