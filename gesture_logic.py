import numpy as np

class EMAFilter:
    """Exponential Moving Average filter for noise reduction."""
    def __init__(self, alpha=0.2):
        self.alpha = alpha
        self.state = None

    def apply(self, value):
        if self.state is None:
            self.state = value
        else:
            self.state = self.alpha * value + (1 - self.alpha) * self.state
        return self.state

class GestureController:
    # Drastically reduced sensitivities for controlled, smooth 3D movement
    def __init__(self, smoothing=0.3, rotation_sensitivity=60.0, zoom_sensitivity=5.0):
        # Smoothing alpha (higher = more smoothing)
        self.smoothing = smoothing
        
        # State variables
        self.rotation_x = 0.0
        self.rotation_y = 0.0
        self.zoom = -10.0
        
        # Velocity for inertia
        self.vel_x = 0.0
        self.vel_y = 0.0
        self.vel_zoom = 0.0
        self.friction = 0.85 # Higher decay (lower value) stops movement faster, preventing jitter
        
        # Filters
        self.filter_pos = EMAFilter(alpha=smoothing)
        self.filter_dist = EMAFilter(alpha=smoothing)
        
        # Thresholds
        self.pinch_trigger_threshold = 0.08
        self.fist_threshold = 3 # Closed fingers
        
        # Sensitivities
        self.rot_sensitivity = rotation_sensitivity
        self.zoom_sensitivity = zoom_sensitivity
        
        # Gesture tracking
        self.active_gesture = "Idle"
        self.is_paused = False
        self.pinch_frames = 0
        
        # Previous positions
        self.prev_pos = None
        self.prev_dist = None

    def process(self, landmarks, tracker):
        """Processes landmarks and updates 3D state with inertia and smoothing."""
        
        # Update gesture status based on current frame heuristics
        is_fist = tracker.is_fist(landmarks)
        is_open = tracker.is_open_hand(landmarks)
        
        if not landmarks:
            self.active_gesture = "Idle"
            self._apply_inertia()
            return self.rotation_x, self.rotation_y, self.zoom

        # 1. GESTURE: PAUSE (Fist)
        if is_fist:
            self.is_paused = True
            self.active_gesture = "Paused"
            self.vel_x, self.vel_y, self.vel_zoom = 0, 0, 0
            return self.rotation_x, self.rotation_y, self.zoom
        else:
            self.is_paused = False

        # 2. GESTURE: RESET (Open Hand)
        if is_open:
            self.active_gesture = "Idle"
            # Smoothly return to default or snap? Let's snap for reset.
            self.rotation_x *= 0.8
            self.rotation_y *= 0.8
            self.zoom = self.zoom * 0.9 + (-10.0 * 0.1)
            self.vel_x, self.vel_y, self.vel_zoom = 0, 0, 0
            self.prev_pos = None
            self.prev_dist = None
            return self.rotation_x, self.rotation_y, self.zoom

        # 3. GESTURE: ROTATE (Index tip movement)
        index_tip = landmarks[8]
        curr_pos = np.array([index_tip['x'], index_tip['y']])
        smoothed_pos = self.filter_pos.apply(curr_pos)
        
        if self.prev_pos is not None:
            delta = smoothed_pos - self.prev_pos
            # Update velocities instead of positions for inertia
            self.vel_y = delta[0] * self.rot_sensitivity
            self.vel_x = delta[1] * self.rot_sensitivity
        
        self.prev_pos = smoothed_pos.copy()

        # 4. GESTURE: PINCH (Thumb + Index distance)
        thumb_tip = landmarks[4]
        raw_dist = np.sqrt((thumb_tip['x'] - index_tip['x'])**2 + 
                           (thumb_tip['y'] - index_tip['y'])**2)
        smoothed_dist = self.filter_dist.apply(raw_dist)

        # Hysteresis & Debouncing for pinch detection
        is_pinching_now = tracker.is_pinch(landmarks, threshold=self.pinch_trigger_threshold)
        
        # Debounce logic: require N consecutive frames of the same gesture to switch
        if is_pinching_now:
            self.pinch_frames += 1
            if self.pinch_frames > 2: # 2 frames debounce
                self.active_gesture = "Pinching"
                if self.prev_dist is not None:
                    dist_delta = smoothed_dist - self.prev_dist
                    self.vel_zoom = -dist_delta * self.zoom_sensitivity
        else:
            self.pinch_frames = 0
            self.active_gesture = "Rotating"
        
        self.prev_dist = smoothed_dist

        
        # Apply physics
        self._apply_inertia()
        
        return self.rotation_x, self.rotation_y, self.zoom

    def _apply_inertia(self):
        # Update positions
        self.rotation_x += self.vel_x
        self.rotation_y += self.vel_y
        self.zoom += self.vel_zoom
        
        # Apply friction
        self.vel_x *= self.friction
        self.vel_y *= self.friction
        self.vel_zoom *= self.friction
        
        # Stop if velocity is very low
        if abs(self.vel_x) < 0.001: self.vel_x = 0
        if abs(self.vel_y) < 0.001: self.vel_y = 0
        if abs(self.vel_zoom) < 0.001: self.vel_zoom = 0
        
        # Clamp zoom
        self.zoom = np.clip(self.zoom, -30.0, -3.0)
