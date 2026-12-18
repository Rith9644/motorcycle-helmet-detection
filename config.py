
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# IP camera settings
CAMERA_URL = "http://192.168.1.24:8080/stream.mjpg"

# AI model settings
MODEL_PATH = BASE_DIR / "models" / "helmet_v1.pt"

CONFIDENCE_THRESHOLD = 0.15
IMAGE_SIZE = 416
DEVICE = "mps"

# Bounding box colors (BGR)
HELMET_COLOR = (0, 255, 0)
NO_HELMET_COLOR = (0, 0, 255)

# Display settings
WINDOW_NAME = "Helmet Detection"
