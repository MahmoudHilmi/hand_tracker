import cv2
import time
import numpy as np
from hand_tracking import HandTracker
from gesture_logic import GestureController
from renderer import Renderer
from paint_engine import PaintEngine

class HUD:
    """Modern AR-Style UI Overlay for dual-mode interaction."""
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.bg_color = (20, 20, 20)
        self.accent_color_3d = (255, 190, 0) # Cyan for 3D
        self.accent_color_paint = (255, 50, 150) # Pink/Purple for Paint
        
    def draw(self, img, fps, gesture, confidence, active_mode, active_tool):
        # Top Left: Toolbar / Mode indicator
        mode_color = self.accent_color_3d if active_mode == "3D MODE" else self.accent_color_paint
        
        cv2.rectangle(img, (10, 10), (250, 90), self.bg_color, -1)
        # Transparency blend for top box
        cv2.line(img, (10, 10), (10, 90), mode_color, 4)
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(img, active_mode, (25, 35), font, 0.7, mode_color, 2)
        cv2.putText(img, f"Tool: {active_tool}", (25, 60), font, 0.5, (200, 200, 200), 1)
        cv2.putText(img, "[1]3D [2]Pen [3]Eraser [C]Clear", (25, 80), font, 0.4, (100, 100, 100), 1)

        # Bottom Left: Tracking HUD
        panel_w, panel_h = 240, 80
        margin = 10
        x, y = margin, self.height - panel_h - margin
        
        cv2.rectangle(img, (x, y), (x + panel_w, y + panel_h), self.bg_color, -1)
        cv2.line(img, (x, y), (x, y + panel_h), mode_color, 3)
        
        cv2.putText(img, "GESTURE", (x + 15, y + 25), font, 0.4, (180, 180, 180), 1)
        cv2.putText(img, gesture.upper(), (x + 15, y + 45), font, 0.6, (255, 255, 255), 2)
        
        conf_color = (0, 255, 0) if confidence == "High" else (0, 255, 255) if confidence == "Medium" else (0, 0, 255)
        cv2.putText(img, f"CONF: {confidence}", (x + 15, y + 70), font, 0.4, conf_color, 1)
        cv2.putText(img, f"FPS: {int(fps)}", (x + panel_w - 70, y + 70), font, 0.5, (0, 255, 0), 1)

def overlay_transparent(background, overlay):
    """Extremely fast RGBA composition using boolean masking."""
    bg_h, bg_w, _ = background.shape
    ol_h, ol_w, _ = overlay.shape
    
    if bg_h != ol_h or bg_w != ol_w:
        overlay = cv2.resize(overlay, (bg_w, bg_h))
        
    # Extract alpha channel
    alpha = overlay[..., 3]
    
    # Mask to only process pixels where the 3D cube actually exists (alpha > 0)
    mask = alpha > 0
    
    if np.any(mask):
        # Extract only the active pixels
        alpha_f = alpha[mask] / 255.0
        alpha_f = alpha_f[..., np.newaxis] # Shape for broadcasting (N, 1)
        
        # Blend only the active pixels
        background[mask] = (overlay[..., :3][mask] * alpha_f + background[mask] * (1 - alpha_f)).astype(np.uint8)
        
    return background

def overlay_paint(background, paint_canvas):
    """Composite paint canvas (black background) onto the main image using masks."""
    # Find all non-black pixels in paint_canvas
    mask = cv2.cvtColor(paint_canvas, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
    
    # Invert mask for background
    mask_inv = cv2.bitwise_not(mask)
    
    # Black out area of drawing in background
    bg_roi = cv2.bitwise_and(background, background, mask=mask_inv)
    
    # Get drawing only
    fg_roi = cv2.bitwise_and(paint_canvas, paint_canvas, mask=mask)
    
    # Add them together
    return cv2.add(bg_roi, fg_roi)

def main():
    cap = cv2.VideoCapture(0)
    width, height = 1280, 720
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    tracker = HandTracker(min_detection_confidence=0.8, min_tracking_confidence=0.7)
    controller = GestureController(smoothing=0.35) # High smoothing for slow rotation
    renderer = Renderer(width=actual_width, height=actual_height)
    paint_engine = PaintEngine(width=actual_width, height=actual_height)
    hud = HUD(actual_width, actual_height)
    
    active_mode = "3D MODE"
    active_tool = "Cube Control"
    
    prev_time = 0
    print("--- AR Dual-Mode Controller Initialized ---")

    while True:
        success, img = cap.read()
        if not success: break
        img = cv2.flip(img, 1)
        
        # Track Hands
        tracker.find_hands(img, active_gesture=controller.active_gesture)
        landmarks = tracker.get_landmarks(img)
        
        # Get raw heuristics directly from tracker to avoid coupling
        is_fist = tracker.is_fist(landmarks)
        is_open = tracker.is_open_hand(landmarks)
        is_pinch = tracker.is_pinch(landmarks, threshold=0.08)
        
        # Mode Logic
        if active_mode == "3D MODE":
            rot_x, rot_y, zoom = controller.process(landmarks, tracker)
            cube_overlay_rgba = renderer.render_to_numpy(rot_x, rot_y, zoom)
            img = overlay_transparent(img, cube_overlay_rgba)
        else:
            # Prevent 3D controller from moving in background
            controller.active_gesture = "Painting" if is_pinch else "Hovering"
            controller._apply_inertia() # let momentum die down naturally
            
            # Draw on canvas
            paint_tool = "Pen" if active_mode == "PAINT MODE" else "Eraser"
            paint_engine.process_input(landmarks, is_fist, is_open, is_pinch, tool=paint_tool)
            
            # Composite paint
            img = overlay_paint(img, paint_engine.get_overlay())
        
        # UI
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time
        hud.draw(img, fps, controller.active_gesture, tracker.get_confidence_level(), active_mode, active_tool)
        
        cv2.imshow("AR Hand Controller Pro", img)
        
        # Keyboard Event Handling
        key = cv2.waitKey(1) & 0xFF
        if key == 27: # ESC
            break
        elif key == ord('1'):
            active_mode = "3D MODE"
            active_tool = "Cube Control"
            paint_engine.prev_pt = None # reset drawing state
        elif key == ord('2'):
            active_mode = "PAINT MODE"
            active_tool = "Pen"
        elif key == ord('3'):
            active_mode = "ERASE MODE"
            active_tool = "Eraser"
        elif key == ord('c') or key == ord('C'):
            paint_engine.clear()
        elif key == ord('p') or key == ord('P'): # Cycle color
            paint_engine.set_color(paint_engine.color_index + 1)
        elif key == ord('+') or key == ord('='): # Brush Size +
            paint_engine.brush_size = min(50, paint_engine.brush_size + 2)
            paint_engine.eraser_size = min(100, paint_engine.eraser_size + 5)
        elif key == ord('-') or key == ord('_'): # Brush Size -
            paint_engine.brush_size = max(2, paint_engine.brush_size - 2)
            paint_engine.eraser_size = max(5, paint_engine.eraser_size - 5)

    cap.release()
    cv2.destroyAllWindows()
    renderer.cleanup()

if __name__ == "__main__":
    main()
