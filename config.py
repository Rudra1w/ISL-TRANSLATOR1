# ISL-Speech Translator Configuration
# Modify these settings to customize the application

# Flask Settings
DEBUG = True
HOST = '0.0.0.0'
PORT = 5000
THREADED = True

# Camera Settings
CAMERA_ID = 0  # 0 for default/built-in camera, 1+ for external cameras
CAMERA_FPS = 30
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# Hand Detection Settings (MediaPipe)
MIN_DETECTION_CONFIDENCE = 0.7  # Range: 0.0-1.0 (higher = stricter)
MIN_TRACKING_CONFIDENCE = 0.5   # Range: 0.0-1.0
MAX_HANDS = 2

# Gesture Recognition Settings
GESTURE_SMOOTHING_WINDOW = 5  # Number of frames to smooth detection
GESTURE_THRESHOLD = 0.7       # Confidence threshold for gesture recognition

# Text-to-Speech Settings
TTS_RATE = 150          # Speech rate (50-300)
TTS_VOLUME = 1.0        # Volume level (0.0-1.0)
TTS_VOICE = 'default'   # Voice selection

# Speech Recognition Settings
STT_TIMEOUT = 5         # Seconds to listen for speech
STT_LANGUAGE = 'en-IN'  # Language code for recognition

# Gesture Database (word to gesture mapping)
GESTURE_MAPPINGS = {
    'hello': 'Wave hand from side to side',
    'goodbye': 'Wave hand up and down',
    'thank you': 'Move hand from chest outward',
    'yes': 'Nod head or move hand up-down',
    'no': 'Shake head or move hand left-right',
    'help': 'Raise both hands',
    'good': 'Thumbs up gesture',
    'bad': 'Thumbs down gesture',
    'please': 'Place hand on chest',
    'sorry': 'Place hand on chest, nod',
    'love': 'Cross hands over heart',
    'water': 'Pinch together and let fall',
    'food': 'Touch lips and sweep outward',
    'sit': 'Bend knees, hands as if sitting',
    'walk': 'Wiggle fingers in walking motion',
    'talk': 'Move hand to mouth, then outward',
    'listen': 'Cup hand to ear',
    'see': 'Point to eyes, then outward',
}

# Logging
LOG_LEVEL = 'INFO'  # DEBUG, INFO, WARNING, ERROR, CRITICAL
LOG_FILE = 'app.log'

# API Settings
MAX_REQUEST_SIZE = 16 * 1024 * 1024  # 16MB max upload
REQUEST_TIMEOUT = 30  # seconds

# Features Toggle
ENABLE_GESTURE_RECOGNITION = True
ENABLE_SPEECH_TO_TEXT = True
ENABLE_TEXT_TO_SPEECH = True
ENABLE_TEXT_TO_GESTURE = True
ENABLE_VIDEO_FEED = True

# Database (for future features)
DATABASE_URL = None  # e.g., 'sqlite:///isl_translator.db'

# Model Paths (for future ML models)
GESTURE_MODEL_PATH = 'models/gesture_model.h5'
POSE_MODEL_PATH = 'models/pose_model.h5'
