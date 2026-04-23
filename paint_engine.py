import cv2
import numpy as np

class PaintEngine:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        # Canvas stores the drawn lines (BGR format, black background)
        self.canvas = np.zeros((height, width, 3), dtype=np.uint8)
        
        self.colors = [
            (0, 255, 255),  # Yellow
            (0, 0, 255),    # Red
            (0, 255, 0),    # Green
            (255, 0, 0)     # Blue
        ]
        self.color_index = 0
        self.brush_size = 8
        self.eraser_size = 40
        
        self.prev_pt = None
        self.is_drawing = False

    def set_color(self, index):
        self.color_index = index % len(self.colors)

    def clear(self):
        self.canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)

    def process_input(self, landmarks, is_fist, is_open, is_pinch, tool="Pen"):
        """Process hand landmarks to draw on the canvas."""
        if not landmarks:
            self.prev_pt = None
            self.is_drawing = False
            return

        # Use index finger tip for drawing
        index_tip = landmarks[8]
        curr_pt = (index_tip['px'], index_tip['py'])
        
        # Stop drawing if fist or open hand (reset gestures)
        if is_fist or is_open:
            self.prev_pt = None
            self.is_drawing = False
            return
            
        # Draw if pinching (like holding a pen) OR just always draw if finger is up?
        # Usually, paint programs use index + middle finger up to move, index only to draw.
        # Let's say: if ONLY index is up -> draw. But we don't have that heuristic.
        # Let's use PINCH to draw (holding the pen to the paper).
        if is_pinch:
            self.is_drawing = True
            if self.prev_pt is not None:
                if tool == "Pen":
                    cv2.line(self.canvas, self.prev_pt, curr_pt, self.colors[self.color_index], self.brush_size, cv2.LINE_AA)
                elif tool == "Eraser":
                    # Draw black line to erase
                    cv2.line(self.canvas, self.prev_pt, curr_pt, (0, 0, 0), self.eraser_size, cv2.LINE_AA)
            self.prev_pt = curr_pt
        else:
            self.is_drawing = False
            self.prev_pt = None

    def get_overlay(self):
        """Return the canvas for compositing."""
        return self.canvas
