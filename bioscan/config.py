"""Settings for the Pi side of the scanner.

Machine-specific values can be overridden with environment variables or CLI
flags. Email credentials are only ever read from the environment.
"""

import os


def _env_int(name, default):
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None


# Camera
CAMERA_INDEX = _env_int("BIOSCAN_CAMERA_INDEX", 0)   # 0 = /dev/video0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CAMERA_WARMUP_FRAMES = 5        # let auto-exposure settle before the first real frame
CAMERA_READ_RETRIES = 3
FRESH_FRAMES_AFTER_MOVE = 2     # skip frames that may be blurred or buffered from before the move

# Model
MODEL_PATH = os.path.join("models", "model.tflite")
INPUT_SIZE = 320
CONF_THRESHOLD = 0.50
NMS_IOU_THRESHOLD = 0.45

TARGET_CLASS_ID = 0             # Arthrospira platensis
CONTAMINANT_CLASS_ID = 1        # Chlorella vulgaris
CLASS_NAMES = {
    TARGET_CLASS_ID: "Arthrospira platensis",
    CONTAMINANT_CLASS_ID: "Chlorella vulgaris",
}
NUM_CLASSES = len(CLASS_NAMES)
CLASS_COLORS_BGR = {TARGET_CLASS_ID: (60, 200, 60), CONTAMINANT_CLASS_ID: (40, 40, 230)}

# Alerts
ALERT_THRESHOLD = 0.02
ALERT_COOLDOWN_S = 900
SAMPLE_NAME = "Culture-A"

SMTP_HOST_ENV = "BIOSCAN_SMTP_HOST"
SMTP_PORT_ENV = "BIOSCAN_SMTP_PORT"
SMTP_USER_ENV = "BIOSCAN_SMTP_USER"
SMTP_PASSWORD_ENV = "BIOSCAN_SMTP_PASSWORD"
EMAIL_FROM_ENV = "BIOSCAN_EMAIL_FROM"
EMAIL_TO_ENV = "BIOSCAN_EMAIL_TO"            # comma-separated
SMTP_TIMEOUT_S = 15

# Stage
SERIAL_PORT = os.environ.get("BIOSCAN_SERIAL_PORT", "/dev/ttyACM0")
BAUD = 115200
SERIAL_READ_TIMEOUT_S = 0.5
MOVE_TIMEOUT_S = 20.0
SETTLE_S = 0.3

GRID_ROWS = 5
GRID_COLS = 5
GRID_PITCH_STEPS = 400          # half-steps per grid cell; calibrate on the real stage

# Output
RESULTS_DIR = "results"
SCAN_LOG_CSV = "scan_log.csv"

# Display
DISPLAY_HOST = "127.0.0.1"
DISPLAY_PORT = 5050
STREAM_FPS = 15
JPEG_QUALITY = 80
