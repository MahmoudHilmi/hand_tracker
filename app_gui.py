import sys
import cv2
import time
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QSlider, QFrame, QColorDialog)
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QImage, QPixmap, QColor, QFont

from hand_tracking import HandTracker
from gesture_logic import GestureController
from renderer import Renderer
from paint_engine import PaintEngine

# Optimized Overlay Functions
def overlay_transparent(background, overlay):
    """Extremely fast RGBA composition using boolean masking."""
    bg_h, bg_w, _ = background.shape
    ol_h, ol_w, _ = overlay.shape
    if bg_h != ol_h or bg_w != ol_w:
        overlay = cv2.resize(overlay, (bg_w, bg_h))
    alpha = overlay[..., 3]
    mask = alpha > 0
    if np.any(mask):
        alpha_f = alpha[mask] / 255.0
        alpha_f = alpha_f[..., np.newaxis]
        background[mask] = (overlay[..., :3][mask] * alpha_f + background[mask] * (1 - alpha_f)).astype(np.uint8)
    return background

def overlay_paint(background, paint_canvas):
    """Composite paint canvas onto the main image using masks."""
    mask = cv2.cvtColor(paint_canvas, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
    mask_inv = cv2.bitwise_not(mask)
    bg_roi = cv2.bitwise_and(background, background, mask=mask_inv)
    fg_roi = cv2.bitwise_and(paint_canvas, paint_canvas, mask=mask)
    return cv2.add(bg_roi, fg_roi)

class ARControllerApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AR Multi-Mode Studio Pro")
        self.setMinimumSize(1400, 760)
        
        # Core Engine Initialization
        self.cap = cv2.VideoCapture(0)
        self.width, self.height = 1280, 720
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        
        # Verify resolution
        actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        self.tracker = HandTracker(min_detection_confidence=0.8, min_tracking_confidence=0.7)
        self.controller = GestureController(smoothing=0.35) 
        self.renderer = Renderer(width=actual_width, height=actual_height)
        self.paint_engine = PaintEngine(width=actual_width, height=actual_height)
        
        # State Variables
        self.active_mode = "3D MODE"
        self.active_tool = "Cube Control"
        self.prev_time = time.time()
        self.fps = 0
        
        self.init_ui()
        
        # Timer for real-time video loop (~30 FPS)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)
        
    def init_ui(self):
        # Apply Dark Theme
        self.setStyleSheet("""
            QMainWindow { background-color: #121212; }
            QLabel { color: #E0E0E0; font-family: 'Segoe UI', Arial; }
            QPushButton { 
                background-color: #2C2C2C; color: #FFFFFF; 
                border: 1px solid #444; border-radius: 6px; 
                padding: 10px; font-size: 14px; font-weight: bold;
            }
            QPushButton:hover { background-color: #3C3C3C; border: 1px solid #00BFFF; }
            QPushButton:pressed { background-color: #1C1C1C; }
            QSlider::groove:horizontal { border: 1px solid #444; height: 8px; background: #222; border-radius: 4px; }
            QSlider::handle:horizontal { background: #00BFFF; width: 14px; margin: -3px 0; border-radius: 7px; }
        """)
        
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(15)
        
        # --- LEFT SIDEBAR ---
        sidebar = QVBoxLayout()
        sidebar.setSpacing(12)
        
        title = QLabel("AR STUDIO")
        title.setFont(QFont("Segoe UI", 20, QFont.Bold))
        title.setStyleSheet("color: #00BFFF;")
        sidebar.addWidget(title)
        
        # Mode Selection
        sidebar.addWidget(self.create_separator())
        sidebar.addWidget(QLabel("INTERACTION MODES"))
        
        self.btn_3d = QPushButton("🎮 3D Control Mode")
        self.btn_3d.clicked.connect(self.set_mode_3d)
        self.btn_3d.setStyleSheet("background-color: #005577; border-color: #00BFFF;") # Active by default
        sidebar.addWidget(self.btn_3d)
        
        self.btn_paint = QPushButton("🖌️ Paint Mode")
        self.btn_paint.clicked.connect(self.set_mode_paint)
        sidebar.addWidget(self.btn_paint)
        
        self.btn_erase = QPushButton("🧽 Eraser Mode")
        self.btn_erase.clicked.connect(self.set_mode_erase)
        sidebar.addWidget(self.btn_erase)
        
        # Tools
        sidebar.addWidget(self.create_separator())
        sidebar.addWidget(QLabel("TOOLS"))
        
        self.btn_clear = QPushButton("🧹 Clear Canvas")
        self.btn_clear.clicked.connect(self.paint_engine.clear)
        sidebar.addWidget(self.btn_clear)
        
        self.btn_color = QPushButton("🎨 Choose Color")
        self.btn_color.clicked.connect(self.pick_color)
        sidebar.addWidget(self.btn_color)
        
        self.btn_reset_3d = QPushButton("🔄 Reset 3D Cube")
        self.btn_reset_3d.clicked.connect(self.reset_3d)
        sidebar.addWidget(self.btn_reset_3d)
        
        # Sliders
        sidebar.addWidget(self.create_separator())
        sidebar.addWidget(QLabel("Brush Size"))
        self.brush_slider = QSlider(Qt.Horizontal)
        self.brush_slider.setMinimum(2)
        self.brush_slider.setMaximum(50)
        self.brush_slider.setValue(self.paint_engine.brush_size)
        self.brush_slider.valueChanged.connect(self.update_brush_size)
        sidebar.addWidget(self.brush_slider)
        
        sidebar.addStretch()
        
        # Status Box
        self.lbl_status = QLabel("Mode: 3D MODE\nTool: Cube Control\nFPS: 0")
        self.lbl_status.setStyleSheet("background-color: #1E1E1E; padding: 10px; border-radius: 5px;")
        sidebar.addWidget(self.lbl_status)
        
        # --- RIGHT MAIN AREA ---
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background-color: #000; border-radius: 8px;")
        self.video_label.setMinimumSize(1000, 560)
        
        sidebar_widget = QWidget()
        sidebar_widget.setLayout(sidebar)
        sidebar_widget.setFixedWidth(250)
        
        main_layout.addWidget(sidebar_widget)
        main_layout.addWidget(self.video_label, 1)

    def create_separator(self):
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        line.setStyleSheet("background-color: #333;")
        return line

    def set_mode_3d(self):
        self.active_mode = "3D MODE"
        self.active_tool = "Cube Control"
        self.paint_engine.prev_pt = None
        self.update_button_styles(self.btn_3d)

    def set_mode_paint(self):
        self.active_mode = "PAINT MODE"
        self.active_tool = "Pen"
        self.update_button_styles(self.btn_paint)

    def set_mode_erase(self):
        self.active_mode = "ERASE MODE"
        self.active_tool = "Eraser"
        self.update_button_styles(self.btn_erase)

    def update_button_styles(self, active_btn):
        # Reset all
        default_style = "background-color: #2C2C2C;"
        self.btn_3d.setStyleSheet(default_style)
        self.btn_paint.setStyleSheet(default_style)
        self.btn_erase.setStyleSheet(default_style)
        # Highlight active
        active_btn.setStyleSheet("background-color: #005577; border-color: #00BFFF;")

    def pick_color(self):
        color = QColorDialog.getColor()
        if color.isValid():
            # PyQt returns RGB, OpenCV needs BGR
            bgr_color = (color.blue(), color.green(), color.red())
            # Hack: add a temporary color to the engine's list and set it
            self.paint_engine.colors.append(bgr_color)
            self.paint_engine.color_index = len(self.paint_engine.colors) - 1

    def update_brush_size(self):
        val = self.brush_slider.value()
        self.paint_engine.brush_size = val
        self.paint_engine.eraser_size = val * 5

    def reset_3d(self):
        self.controller.rotation_x = 0
        self.controller.rotation_y = 0
        self.controller.zoom = -10.0
        self.controller.vel_x = 0
        self.controller.vel_y = 0

    def update_frame(self):
        success, img = self.cap.read()
        if not success:
            return
            
        img = cv2.flip(img, 1)
        
        # 1. Track Hands
        self.tracker.find_hands(img, active_gesture=self.controller.active_gesture)
        landmarks = self.tracker.get_landmarks(img)
        
        is_fist = self.tracker.is_fist(landmarks)
        is_open = self.tracker.is_open_hand(landmarks)
        is_pinch = self.tracker.is_pinch(landmarks, threshold=0.08)
        
        # 2. Process Modes
        if self.active_mode == "3D MODE":
            rot_x, rot_y, zoom = self.controller.process(landmarks, self.tracker)
            cube_overlay_rgba = self.renderer.render_to_numpy(rot_x, rot_y, zoom)
            img = overlay_transparent(img, cube_overlay_rgba)
        else:
            self.controller.active_gesture = "Painting" if is_pinch else "Hovering"
            self.controller._apply_inertia() # let momentum die down naturally
            
            paint_tool = "Pen" if self.active_mode == "PAINT MODE" else "Eraser"
            self.paint_engine.process_input(landmarks, is_fist, is_open, is_pinch, tool=paint_tool)
            img = overlay_paint(img, self.paint_engine.get_overlay())
        
        # 3. Update Status
        curr_time = time.time()
        self.fps = 1 / (curr_time - self.prev_time) if (curr_time - self.prev_time) > 0 else 0
        self.prev_time = curr_time
        
        status_text = f"Mode: {self.active_mode}\nTool: {self.active_tool}\nFPS: {int(self.fps)}\nConf: {self.tracker.get_confidence_level()}"
        self.lbl_status.setText(status_text)
        
        # 4. Convert Image for PyQt
        # OpenCV uses BGR, PyQt uses RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = img_rgb.shape
        bytes_per_line = ch * w
        qt_img = QImage(img_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        
        # Scale to fit label while maintaining aspect ratio
        pixmap = QPixmap.fromImage(qt_img).scaled(
            self.video_label.width(), self.video_label.height(), 
            Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.video_label.setPixmap(pixmap)

    def closeEvent(self, event):
        """Cleanup resources on close."""
        self.cap.release()
        self.renderer.cleanup()
        event.accept()

def main():
    app = QApplication(sys.argv)
    window = ARControllerApp()
    window.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
