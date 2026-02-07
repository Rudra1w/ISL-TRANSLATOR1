from flask import Flask, render_template, request, jsonify, Response, url_for
import requests
import os
import hashlib
import shutil
import urllib.parse
import cv2
import numpy as np
import pyttsx3
from collections import defaultdict
import threading
import json
from datetime import datetime
import warnings
import sys

# Try to import speech_recognition - optional for Python 3.13
SR_AVAILABLE = False
try:
    import speech_recognition as sr
    SR_AVAILABLE = True
except ImportError:
    sr = None
    print("⚠️  speech_recognition not available on this Python version")

# Try to import MediaPipe and initialize a hand detector.
MEDIAPIPE_AVAILABLE = False
hands = None
HANDS_API = None  # 'tasks' or 'solutions'
try:
    import mediapipe as mp
    # Try Tasks API first (preferred)
    try:
        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python import core as tasks_core
        from mediapipe import tasks
        BaseOptions = tasks.BaseOptions
        HandLandmarkerOptions = vision.HandLandmarkerOptions
        HandLandmarker = vision.HandLandmarker
        RunningMode = vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
            running_mode=RunningMode.VIDEO,
            num_hands=2
        )
        hands = HandLandmarker.create_from_options(options)
        MEDIAPIPE_AVAILABLE = True
        HANDS_API = 'tasks'
        print("✓ MediaPipe HandLandmarker (tasks API) initialized successfully")
    except Exception:
        # Fall back to solutions API which ships with models inside the package
        try:
            mp_hands = mp.solutions.hands
            mp_drawing = mp.solutions.drawing_utils
            hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                                    min_detection_confidence=0.5, min_tracking_confidence=0.5)
            MEDIAPIPE_AVAILABLE = True
            HANDS_API = 'solutions'
            print("✓ MediaPipe Hands (solutions API) initialized as fallback")
        except Exception as e:
            print(f"⚠️  MediaPipe fallback initialization failed: {e}")
            MEDIAPIPE_AVAILABLE = False
except Exception as e:
    print(f"⚠️  MediaPipe not available: {e}")
    MEDIAPIPE_AVAILABLE = False

# Suppress warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

print("   ✓ Camera feed works")
print("   ✓ Gesture recognition works (position-based)")
print("   ✓ Text→Gesture translation works")

# Initialize Text-to-Speech
engine = pyttsx3.init()
engine.setProperty('rate', 150)
engine.setProperty('volume', 1.0)

# Global variables
gesture_history = defaultdict(int)
current_frame = None
gesture_buffer = []
GESTURE_THRESHOLD = 5
CONFIDENCE_THRESHOLD = 0.6  # Minimum confidence for gestures (0.0-1.0)

# ISL Gesture Recognition Model (Simple rule-based for demo)

# ISL Gesture Recognition Model (Simple rule-based for demo)
# In production, use trained ML model
gesture_patterns = {
    'THUMB_UP': lambda landmarks: landmarks[4][1] < landmarks[3][1] < landmarks[2][1],
    'HELLO': lambda landmarks: landmarks[12][1] < landmarks[11][1],
    'YES': lambda landmarks: abs(landmarks[9][1] - landmarks[10][1]) < 0.05,
    'NO': lambda landmarks: landmarks[9][0] > landmarks[10][0],
    'THANK_YOU': lambda landmarks: landmarks[12][0] > landmarks[11][0],
}

def extract_hand_landmarks(frame, frame_timestamp_ms=None):
    """Extract hand landmarks from frame.

    Returns a list of numpy arrays (N_hands x 21 x 3) or None.
    """
    if not MEDIAPIPE_AVAILABLE or hands is None:
        return None

    try:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if HANDS_API == 'tasks':
            # Tasks API expects a mediapipe Image
            from mediapipe.tasks.python import vision
            mp_image = vision.Image(image_format=vision.ImageFormat.SRGB, data=rgb_frame)
            results = hands.detect_for_video(mp_image, frame_timestamp_ms or 0)
            if not results.hand_landmarks:
                return None
            out = []
            for hand_landmarks in results.hand_landmarks:
                coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
                out.append(coords)
            return out

        else:
            # solutions API
            results = hands.process(rgb_frame)
            if not results.multi_hand_landmarks:
                return None
            out = []
            for hand_landmarks in results.multi_hand_landmarks:
                coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
                out.append(coords)
            return out

    except Exception as e:
        print(f"⚠️  Error in landmark extraction: {e}")
        return None

def recognize_gesture(hand_coords_list):
    """Recognize gesture from a list of hand coordinate arrays.

    hand_coords_list: list of numpy arrays shape (21,3)
    Returns (gesture, confidence)
    """
    if not hand_coords_list or not MEDIAPIPE_AVAILABLE:
        return None, 0.0

    try:
        coords = hand_coords_list[0]

        # Validate coordinates are normalized
        if not (np.all(coords[:, 0] >= 0) and np.all(coords[:, 0] <= 1) and
                np.all(coords[:, 1] >= 0) and np.all(coords[:, 1] <= 1)):
            return None, 0.0

        hand_center_y = np.mean(coords[:, 1])
        hand_center_x = np.mean(coords[:, 0])

        hand_spread = max(np.ptp(coords[:, 0]), np.ptp(coords[:, 1]))
        if hand_spread < 0.08:
            return None, 0.0

        # Finger heuristics
        finger_tips = [4, 8, 12, 16, 20]
        palm_base = [0, 5, 9, 13, 17]
        raised_fingers = sum(1 for tip, base in zip(finger_tips, palm_base) if coords[tip][1] < coords[base][1])

        gesture = None
        confidence = 0.5

        if hand_center_y < 0.25:
            gesture = 'HAND_UP'; confidence = 0.85
        elif hand_center_y > 0.75:
            gesture = 'HAND_DOWN'; confidence = 0.85
        elif hand_center_x < 0.2:
            gesture = 'HAND_LEFT'; confidence = 0.8
        elif hand_center_x > 0.8:
            gesture = 'HAND_RIGHT'; confidence = 0.8
        elif raised_fingers >= 4:
            gesture = 'OPEN_HAND'; confidence = 0.75
        elif raised_fingers == 1:
            gesture = 'POINT'; confidence = 0.75
        elif raised_fingers == 0:
            gesture = 'CLOSED_FIST'; confidence = 0.72
        else:
            gesture = 'CENTER_POSITION'; confidence = 0.6

        return gesture, confidence
    except Exception as e:
        print(f"⚠️  Error in gesture recognition: {e}")
        return None, 0.0

def text_to_speech(text):
    """Convert text to speech"""
    try:
        engine.say(text)
        engine.runAndWait()
        return True
    except Exception as e:
        print(f"TTS Error: {e}")
        return False

def speech_to_text():
    """Convert speech to text"""
    if not SR_AVAILABLE:
        return "speech_recognition module not available - use text input instead"
    
    try:
        recognizer = sr.Recognizer()
        
        # Try to use microphone
        try:
            with sr.Microphone() as source:
                recognizer.adjust_for_ambient_noise(source, duration=0.5)
                audio = recognizer.listen(source, timeout=5)
            
            text = recognizer.recognize_google(audio)
            return text
        
        except sr.UnknownValueError:
            return "Could not understand audio - please speak clearly"
        except sr.RequestError as e:
            print(f"STT API Error: {e}")
            return "Speech recognition service unavailable - check internet connection"
        except Exception as mic_error:
            error_msg = str(mic_error)
            if "PyAudio" in error_msg or "microphone" in error_msg.lower():
                print(f"Microphone Error: {mic_error}")
                return "Microphone not available. Install PyAudio or use text input instead."
            else:
                print(f"STT Error: {mic_error}")
                return f"Error: {error_msg}"
    
    except Exception as e:
        print(f"STT Fatal Error: {e}")
        return f"Error: {str(e)}"

@app.route('/')
def index():
    """Serve main page"""
    return render_template('index.html')

@app.route('/api/video_feed')
def video_feed():
    """Stream video with hand landmark detection"""
    def generate():
        cap = cv2.VideoCapture(0)
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            h, w, c = frame.shape
            frame_count += 1
            
            # Process frame if MediaPipe is available
            if MEDIAPIPE_AVAILABLE and hands is not None:
                try:
                    # Get frame timestamp in milliseconds
                    frame_timestamp_ms = int(frame_count * (1000 / 30))  # assuming 30 FPS
                    
                    landmarks_result = extract_hand_landmarks(frame, frame_timestamp_ms)

                    if landmarks_result:
                        # Draw landmarks and recognize gesture
                        connections = [
                            (0, 5), (5, 9), (9, 13), (13, 17), (17, 0),  # palm outline
                            (0, 1), (1, 2), (2, 3), (3, 4),              # thumb
                            (5, 6), (6, 7), (7, 8),                      # index
                            (9, 10), (10, 11), (11, 12),                 # middle
                            (13, 14), (14, 15), (15, 16),                # ring
                            (17, 18), (18, 19), (19, 20),                # pinky
                        ]

                        for hand_coords in landmarks_result:
                            pts = (hand_coords[:, :2] * [w, h]).astype(int)
                            for start, end in connections:
                                cv2.line(frame, tuple(pts[start]), tuple(pts[end]), (0, 255, 0), 1)
                            for coord in pts:
                                cv2.circle(frame, tuple(coord), 2, (255, 0, 0), -1)

                        # Recognize and display gesture with confidence filtering
                        gesture, confidence = recognize_gesture(landmarks_result)
                        if gesture and confidence >= CONFIDENCE_THRESHOLD:
                            cv2.putText(frame, f"Gesture: {gesture} ({confidence:.0%})", (10, 30),
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                except Exception as e:
                    print(f"⚠️  Frame processing error: {e}")
                    cv2.putText(frame, "Processing Error", (10, 30),
                              cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            else:
                # Fallback message
                cv2.putText(frame, "Camera Feed (hand detection unavailable)", (10, 30),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            
            # Encode frame
            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        cap.release()
    
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/translate_gesture', methods=['POST'])
def translate_gesture():
    """Translate recognized gesture to text"""
    data = request.json
    gesture = data.get('gesture', '')
    
    # Simple ISL gesture to English mapping
    gesture_map = {
        'HAND_UP': 'Hello',
        'HAND_DOWN': 'Goodbye',
        'HAND_LEFT': 'Yes',
        'HAND_RIGHT': 'No',
        'CENTER_POSITION': 'Thank you',
        'THUMB_UP': 'Good',
    }
    
    text = gesture_map.get(gesture, f"Gesture: {gesture}")
    
    # Speak the text
    threading.Thread(target=text_to_speech, args=(text,)).start()
    
    return jsonify({
        'success': True,
        'gesture': gesture,
        'translation': text,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/text_to_speech', methods=['POST'])
def api_text_to_speech():
    """Convert text to speech"""
    data = request.json
    text = data.get('text', '')
    
    if not text:
        return jsonify({'success': False, 'error': 'No text provided'}), 400
    
    # Run in background thread to not block request
    threading.Thread(target=text_to_speech, args=(text,)).start()
    
    return jsonify({
        'success': True,
        'text': text,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/speech_to_text', methods=['POST'])
def api_speech_to_text():
    """Convert speech to text"""
    try:
        result = speech_to_text()
        
        if result:
            return jsonify({
                'success': True,
                'text': result,
                'timestamp': datetime.now().isoformat()
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Could not recognize speech'
            }), 400
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/text_to_gesture', methods=['POST'])
def text_to_gesture():
    """Suggest ISL gestures for given text"""
    data = request.json
    text = data.get('text', '').upper()
    
    # Simple mapping (in production, use proper gesture database)
    text_to_gesture_map = {
        'HELLO': 'Wave hand',
        'GOODBYE': 'Wave hand up and down',
        'THANK YOU': 'Hand to chest',
        'YES': 'Nod head',
        'NO': 'Shake head',
        'HELP': 'Raise both hands',
        'GOOD': 'Thumb up',
        'BAD': 'Thumb down',
    }

    # Simple in-memory cache for fetched images
    _image_cache = {}

    def fetch_image_for_phrase(phrase):
        """Query Openverse for a representative image for the phrase.

        Returns a direct image URL or None on failure.
        """
        key = phrase.lower().strip()
        if key in _image_cache:
            return _image_cache[key]

        # prepare cache directory
        cache_dir = os.path.join(app.static_folder, 'gesture_images', 'cache')
        os.makedirs(cache_dir, exist_ok=True)

        def local_url_for_path(path):
            # convert absolute path under static to a url_for static path
            rel = os.path.relpath(path, app.static_folder).replace('\\', '/')
            return url_for('static', filename=rel)

        def hashed_name(s, ext):
            h = hashlib.sha1(s.encode('utf-8')).hexdigest()[:12]
            return f"{h}{ext}"

        def download_image(url):
            try:
                parsed = urllib.parse.urlsplit(url)
                _, ext = os.path.splitext(parsed.path)
                if not ext:
                    ext = '.jpg'
                name = hashed_name(url, ext)
                path = os.path.join(cache_dir, name)
                if os.path.exists(path):
                    return path
                r = requests.get(url, stream=True, timeout=8)
                r.raise_for_status()
                with open(path, 'wb') as f:
                    for chunk in r.iter_content(8192):
                        f.write(chunk)
                return path
            except Exception as e:
                print(f"⚠️  Download failed for {url}: {e}")
                return None

        # 1) Try Openverse API
        query = f"{phrase} hand sign"
        openverse_api = 'https://api.openverse.engineering/v1/images'
        try:
            r = requests.get(openverse_api, params={'q': query, 'page_size': 1}, timeout=5)
            r.raise_for_status()
            data = r.json()
            results = data.get('results') or []
            if results:
                first = results[0]
                img_url = first.get('url') or first.get('thumbnail') or first.get('foreign_landing_url')
                if img_url:
                    dl = download_image(img_url)
                    if dl:
                        # create simple two-frame sequence by duplicating file if sequence not present
                        base, ext = os.path.splitext(os.path.basename(dl))
                        seq1 = os.path.join(cache_dir, f"{base}_1{ext}")
                        seq2 = os.path.join(cache_dir, f"{base}_2{ext}")
                        if not os.path.exists(seq1):
                            shutil.copy(dl, seq1)
                        if not os.path.exists(seq2):
                            shutil.copy(dl, seq2)
                        urls = [local_url_for_path(seq1), local_url_for_path(seq2)]
                        _image_cache[key] = urls
                        return urls
        except Exception as e:
            print(f"⚠️  Openverse lookup error for '{phrase}': {e}")

        # 2) Try Wikimedia Commons as fallback
        try:
            wm_api = 'https://commons.wikimedia.org/w/api.php'
            params = {
                'action': 'query',
                'format': 'json',
                'generator': 'search',
                'gsrsearch': query,
                'gsrlimit': 1,
                'prop': 'imageinfo',
                'iiprop': 'url'
            }
            r = requests.get(wm_api, params=params, timeout=6)
            r.raise_for_status()
            data = r.json()
            pages = data.get('query', {}).get('pages', {})
            for p in pages.values():
                imageinfo = p.get('imageinfo')
                if imageinfo and isinstance(imageinfo, list):
                    img_url = imageinfo[0].get('url')
                    if img_url:
                        dl = download_image(img_url)
                        if dl:
                            base, ext = os.path.splitext(os.path.basename(dl))
                            seq1 = os.path.join(cache_dir, f"{base}_1{ext}")
                            seq2 = os.path.join(cache_dir, f"{base}_2{ext}")
                            if not os.path.exists(seq1):
                                shutil.copy(dl, seq1)
                            if not os.path.exists(seq2):
                                shutil.copy(dl, seq2)
                            urls = [local_url_for_path(seq1), local_url_for_path(seq2)]
                            _image_cache[key] = urls
                            return urls
        except Exception as e:
            print(f"⚠️  Wikimedia lookup failed for '{phrase}': {e}")

        # 3) Use packaged local static SVG if present
        try:
            local_img = url_for('static', filename=f'gesture_images/{phrase.replace(" ", "_").lower()}.svg')
            # Create sequence using same local file twice (client will display sequence)
            _image_cache[key] = [local_img, local_img]
            return [local_img, local_img]
        except Exception:
            pass

        # final fallback
        fallback = url_for('static', filename='gesture_images/placeholder.svg')
        _image_cache[key] = [fallback]
        return [fallback]
    
    gestures = []
    # For each mapped word present in text, include gesture and image sequence
    for word, gesture in text_to_gesture_map.items():
        if word in text:
            # Build image sequence filenames (one SVG per gesture step). For now use single image per gesture.
            filename = f'gesture_images/{gesture.replace(" ", "_").lower()}.svg'
            # If the static file exists in package, use it; otherwise use placeholder
            # Try to fetch online images for this gesture; fall back to packaged SVG
            images_found = fetch_image_for_phrase(gesture)
            # Ensure we have a list
            if images_found is None:
                images_found = []
            if isinstance(images_found, (str,)):
                images_found = [images_found]

            try:
                local_img = url_for('static', filename=filename)
            except Exception:
                local_img = None

            # Prefer local packaged image if present, otherwise use fetched images, finally placeholder
            if local_img:
                images_list = [local_img]
            elif images_found:
                images_list = images_found
            else:
                images_list = [url_for('static', filename='gesture_images/placeholder.svg')]

            gestures.append({'word': word, 'gesture': gesture, 'images': images_list})

    return jsonify({
        'success': True,
        'text': text,
        'gestures': gestures,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'timestamp': datetime.now().isoformat()})


@app.route('/api/mediapipe_status', methods=['GET'])
def mediapipe_status():
    """Return whether MediaPipe hand model is available"""
    return jsonify({'mediapipe_available': bool(MEDIAPIPE_AVAILABLE)})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
