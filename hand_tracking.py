import cv2
import mediapipe as mp
import numpy as np
import os
import urllib.request
import time

# Robust imports for different mediapipe versions/environments
USING_TASKS_API = False
try:
    import mediapipe.solutions.hands as mp_hands
    import mediapipe.solutions.drawing_utils as mp_drawing
    import mediapipe.solutions.drawing_styles as mp_styles
    USING_TASKS_API = False
except (ImportError, AttributeError):
    try:
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        USING_TASKS_API = True
    except (ImportError, AttributeError):
        raise ImportError("MediaPipe components not found. Please install with 'pip install mediapipe'")

class HandTracker:
    def __init__(self, min_detection_confidence=0.7, min_tracking_confidence=0.5):
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.confidence_score = 0.0
        
        if USING_TASKS_API:
            self._init_tasks_api()
        else:
            self._init_solutions_api()

    def _init_solutions_api(self):
        self.mp_hands = mp_hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence
        )
        self.mp_draw = mp_drawing
        self.mp_styles = mp_styles
        self.results = None

    def _init_tasks_api(self):
        model_path = "hand_landmarker.task"
        if not os.path.exists(model_path):
            print(f"Downloading MediaPipe model...")
            url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
            urllib.request.urlretrieve(url, model_path)
        
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE, # IMAGE mode is stable; smoothing is handled by EMA
            num_hands=1,
            min_hand_detection_confidence=self.min_detection_confidence,
            min_hand_presence_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.results = None

    def find_hands(self, img, draw=True, active_gesture="Idle"):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        if USING_TASKS_API:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
            self.results = self.detector.detect(mp_image)
            
            # Confidence score (Tasks API provides this)
            if self.results.hand_landmarks:
                self.confidence_score = self.results.hand_score_thresholds[0] if hasattr(self.results, 'hand_score_thresholds') else 0.8
            else:
                self.confidence_score = 0.0

            if draw and self.results.hand_landmarks:
                self._draw_landmarks_manual(img, self.results.hand_landmarks[0], active_gesture)
        else:
            self.results = self.hands.process(img_rgb)
            
            if self.results.multi_handedness:
                self.confidence_score = self.results.multi_handedness[0].classification[0].score
            else:
                self.confidence_score = 0.0

            if draw and self.results.multi_hand_landmarks:
                # Use standard drawing but with some custom style
                for hand_lms in self.results.multi_hand_landmarks:
                    self.mp_draw.draw_landmarks(
                        img, 
                        hand_lms, 
                        self.mp_hands.HAND_CONNECTIONS,
                        self.mp_styles.get_default_hand_landmarks_style(),
                        self.mp_styles.get_default_hand_connections_style()
                    )
        return img

    def _draw_landmarks_manual(self, img, landmarks, active_gesture):
        h, w, _ = img.shape
        # Joint connections (standard MediaPipe hand map)
        connections = [
            (0,1), (1,2), (2,3), (3,4),       # Thumb
            (0,5), (5,6), (6,7), (7,8),       # Index
            (5,9), (9,10), (10,11), (11,12),  # Middle
            (9,13), (13,14), (14,15), (15,16),# Ring
            (13,17), (0,17), (17,18), (18,19), (19,20) # Pinky
        ]
        
        # Color based on gesture
        line_color = (255, 255, 255)
        if active_gesture == "Rotating": line_color = (0, 255, 255)
        elif active_gesture == "Pinching": line_color = (0, 255, 0)
        elif active_gesture == "Paused": line_color = (0, 0, 255)
        
        # Draw connections
        for start, end in connections:
            pt1 = (int(landmarks[start].x * w), int(landmarks[start].y * h))
            pt2 = (int(landmarks[end].x * w), int(landmarks[end].y * h))
            cv2.line(img, pt1, pt2, line_color, 2)
            
        # Draw joints
        for i, lm in enumerate(landmarks):
            cx, cy = int(lm.x * w), int(lm.y * h)
            # Highlight index and thumb tips
            if i in [4, 8]:
                cv2.circle(img, (cx, cy), 8, line_color, -1)
                cv2.circle(img, (cx, cy), 10, (255, 255, 255), 1)
            else:
                cv2.circle(img, (cx, cy), 4, (255, 255, 255), -1)

    def get_landmarks(self, img):
        landmarks = []
        if USING_TASKS_API:
            if self.results and self.results.hand_landmarks:
                h, w, _ = img.shape
                for id, lm in enumerate(self.results.hand_landmarks[0]):
                    landmarks.append({'id': id, 'x': lm.x, 'y': lm.y, 'z': lm.z, 'px': int(lm.x*w), 'py': int(lm.y*h)})
        else:
            if self.results and self.results.multi_hand_landmarks:
                h, w, _ = img.shape
                for id, lm in enumerate(self.results.multi_hand_landmarks[0].landmark):
                    landmarks.append({'id': id, 'x': lm.x, 'y': lm.y, 'z': lm.z, 'px': int(lm.x*w), 'py': int(lm.y*h)})
        return landmarks

    def get_confidence_level(self):
        if self.confidence_score > 0.8: return "High"
        if self.confidence_score > 0.5: return "Medium"
        if self.confidence_score > 0.0: return "Low"
        return "None"

    def is_fist(self, landmarks):
        """Detect if the hand is in a fist state (fingers folded)."""
        if not landmarks: return False
        # Finger tips: 8, 12, 16, 20
        # Finger joints for comparison: 6, 10, 14, 18
        tips = [8, 12, 16, 20]
        pips = [6, 10, 14, 18]
        closed_fingers = 0
        for tip, pip in zip(tips, pips):
            # In MediaPipe, Y decreases as you go UP. 
            # If tip is lower than pip, finger is folded.
            if landmarks[tip]['y'] > landmarks[pip]['y']:
                closed_fingers += 1
        return closed_fingers >= 3

    def is_open_hand(self, landmarks):
        """Detect if all fingers are extended."""
        if not landmarks: return False
        tips = [8, 12, 16, 20]
        pips = [6, 10, 14, 18]
        open_fingers = 0
        for tip, pip in zip(tips, pips):
            if landmarks[tip]['y'] < landmarks[pip]['y']:
                open_fingers += 1
        return open_fingers >= 4

    def is_pinch(self, landmarks, threshold=0.06):
        """Detect if thumb and index finger are pinching."""
        if not landmarks: return False
        # Thumb tip (4) and Index tip (8)
        t = landmarks[4]
        i = landmarks[8]
        dist = np.sqrt((t['x'] - i['x'])**2 + (t['y'] - i['y'])**2)
        return dist < threshold
