
import cv2
from config import CAMERA_URL


class IPCamera:

    def __init__(self, url=CAMERA_URL):
        self.url = url
        self.camera = None

    # Connect to IP camera
    def connect(self):
        self.release()
        self.camera = cv2.VideoCapture(self.url)

        if self.camera.isOpened():
            print("IP camera connected successfully!")
            return True

        print("Cannot connect to IP camera.")
        self.release()
        return False

    # Read video frame
    def read(self):
        if self.camera is None:
            return False, None

        return self.camera.read()

    # Check camera connection
    def is_connected(self):
        return (
            self.camera is not None
            and self.camera.isOpened()
        )

    # Release camera resources
    def release(self):
        if self.camera is not None:
            self.camera.release()
            self.camera = None
