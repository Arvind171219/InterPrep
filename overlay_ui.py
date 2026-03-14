"""Overlay UI module - floating transparent window, invisible to screen sharing."""

import ctypes
import sys

from PyQt6.QtWidgets import (
    QWidget,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QSlider,
)
from PyQt6.QtCore import Qt, pyqtSignal, QEvent
from PyQt6.QtGui import QPainter, QColor, QPen


# ---- Windows API: Exclude window from screen capture ----

WDA_EXCLUDEFROMCAPTURE = 0x00000011

def exclude_from_capture(hwnd):
    """Mark window as invisible to screen sharing (Teams, Zoom, Meet).
    Uses SetWindowDisplayAffinity with WDA_EXCLUDEFROMCAPTURE (Windows 10 2004+).
    """
    if sys.platform != "win32":
        return False
    try:
        result = ctypes.windll.user32.SetWindowDisplayAffinity(
            ctypes.c_void_p(hwnd), WDA_EXCLUDEFROMCAPTURE
        )
        return bool(result)
    except Exception:
        return False


# ---- Catppuccin Mocha Theme (semi-transparent) ----

STYLE = """
QWidget#overlay {
    background-color: rgba(30, 30, 46, 230);
    border-radius: 12px;
}
QLabel#title {
    color: #cdd6f4;
    font-size: 15px;
    font-weight: bold;
    padding: 4px;
}
QLabel#status {
    color: #a6adc8;
    font-size: 11px;
    padding: 2px 4px;
}
QLabel#opacity_label {
    color: #6c7086;
    font-size: 10px;
    padding: 0px;
}
QLabel#drag_handle {
    color: #585b70;
    font-size: 16px;
    padding: 0 6px;
}
QLabel#drag_handle:hover {
    color: #89b4fa;
}
QTextEdit {
    background-color: rgba(24, 24, 37, 200);
    color: #cdd6f4;
    border: 1px solid rgba(69, 71, 90, 150);
    border-radius: 8px;
    font-family: 'Consolas', 'Courier New', monospace;
    font-size: 13px;
    padding: 8px;
    selection-background-color: #585b70;
}
QPushButton {
    font-size: 13px;
    font-weight: 600;
    padding: 8px 16px;
    border-radius: 8px;
    border: none;
}
QPushButton#voice_btn {
    background-color: rgba(137, 180, 250, 220);
    color: #1e1e2e;
}
QPushButton#voice_btn:hover {
    background-color: rgba(116, 199, 236, 220);
}
QPushButton#voice_btn[active="true"] {
    background-color: rgba(243, 139, 168, 220);
    color: #1e1e2e;
}
QPushButton#capture_btn {
    background-color: rgba(166, 227, 161, 220);
    color: #1e1e2e;
}
QPushButton#capture_btn:hover {
    background-color: rgba(148, 226, 213, 220);
}
QPushButton#capture_btn[active="true"] {
    background-color: rgba(243, 139, 168, 220);
    color: #1e1e2e;
}
QPushButton#close_btn {
    background-color: rgba(243, 139, 168, 220);
    color: #1e1e2e;
    font-size: 12px;
    padding: 4px 10px;
    border-radius: 6px;
}
QPushButton#close_btn:hover {
    background-color: rgba(235, 160, 172, 220);
}
QPushButton#clear_btn {
    background-color: rgba(69, 71, 90, 200);
    color: #cdd6f4;
    font-size: 12px;
    padding: 4px 10px;
    border-radius: 6px;
}
QPushButton#clear_btn:hover {
    background-color: rgba(88, 91, 112, 200);
}
QPushButton#hide_btn {
    background-color: rgba(137, 180, 250, 100);
    color: #cdd6f4;
    font-size: 10px;
    padding: 3px 8px;
    border-radius: 6px;
}
QPushButton#hide_btn:hover {
    background-color: rgba(137, 180, 250, 160);
}
QSlider::groove:horizontal {
    height: 4px;
    background: #45475a;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #89b4fa;
    width: 12px;
    height: 12px;
    margin: -4px 0;
    border-radius: 6px;
}
"""


class OverlayUI(QWidget):
    """Frameless, always-on-top, transparent, draggable overlay window.

    - Semi-transparent background (adjustable via opacity slider)
    - Invisible to screen sharing (Teams, Zoom, Meet) via Windows API
    - Two mode buttons: Voice Listen / Screen Capture
    - Thread-safe UI updates via Qt signals
    """

    sig_append = pyqtSignal(str)
    sig_status = pyqtSignal(str)

    BORDER = 8  # resize grip width in pixels

    def __init__(self):
        super().__init__()
        self.setObjectName("overlay")
        self.setWindowTitle("InterPrep")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMinimumSize(400, 300)
        self.resize(750, 600)
        self.setWindowOpacity(0.9)
        self._drag_pos = None
        self._resize_dir = None
        self.setMouseTracking(True)

        self._init_widgets()
        self._init_layout()
        self._connect_signals()
        self.setStyleSheet(STYLE)

    def showEvent(self, event):
        super().showEvent(event)
        self.status_label.setText("Ready - Click a button to start")
        # Auto-hide from screen sharing on startup
        self._auto_hide_from_capture()

    # ---- Setup ----

    def _init_widgets(self):
        # Drag handle - visible grip icon
        self.drag_handle = QLabel("\u2630")  # hamburger icon ☰
        self.drag_handle.setObjectName("drag_handle")
        self.drag_handle.setCursor(Qt.CursorShape.SizeAllCursor)
        self.drag_handle.installEventFilter(self)

        self.title_label = QLabel("InterPrep")
        self.title_label.setObjectName("title")
        self.title_label.installEventFilter(self)

        self.status_label = QLabel("Ready - Click a button to start")
        self.status_label.setObjectName("status")

        self.btn_voice = QPushButton("Start Voice Listen")
        self.btn_voice.setObjectName("voice_btn")
        self.btn_voice.setProperty("active", False)

        self.btn_capture = QPushButton("Start Screen Capture")
        self.btn_capture.setObjectName("capture_btn")
        self.btn_capture.setProperty("active", False)

        self.clear_btn = QPushButton("Clear")
        self.clear_btn.setObjectName("clear_btn")

        self.close_btn = QPushButton("X")
        self.close_btn.setObjectName("close_btn")
        self.close_btn.setFixedWidth(32)

        # Opacity slider
        self.opacity_label = QLabel("Opacity")
        self.opacity_label.setObjectName("opacity_label")
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(20, 100)
        self.opacity_slider.setValue(90)
        self.opacity_slider.setFixedWidth(100)

        self.hide_btn = QPushButton("Hide from Share")
        self.hide_btn.setObjectName("hide_btn")
        self._hidden_from_capture = False

        self.output = QTextEdit()
        self.output.setReadOnly(True)
        self.output.setPlaceholderText("Answers will appear here in real-time...")

    def _init_layout(self):
        # Title bar row
        title_bar = QHBoxLayout()
        title_bar.addWidget(self.drag_handle)
        title_bar.addWidget(self.title_label)
        title_bar.addStretch()
        title_bar.addWidget(self.opacity_label)
        title_bar.addWidget(self.opacity_slider)
        title_bar.addWidget(self.hide_btn)
        title_bar.addWidget(self.clear_btn)
        title_bar.addWidget(self.close_btn)

        # Mode buttons row
        btn_row = QHBoxLayout()
        btn_row.addWidget(self.btn_voice)
        btn_row.addWidget(self.btn_capture)

        # Root layout — extra margins so border area is exposed for resize
        root = QVBoxLayout()
        b = self.BORDER
        root.setContentsMargins(b + 4, b + 2, b + 4, b + 4)
        root.setSpacing(8)
        root.addLayout(title_bar)
        root.addWidget(self.status_label)
        root.addLayout(btn_row)
        root.addWidget(self.output, stretch=1)
        self.setLayout(root)

    def _connect_signals(self):
        self.clear_btn.clicked.connect(lambda: self.output.clear())
        self.close_btn.clicked.connect(self.close)
        self.hide_btn.clicked.connect(self._toggle_capture_hide)
        self.opacity_slider.valueChanged.connect(self._on_opacity_changed)
        self.sig_append.connect(self._on_append)
        self.sig_status.connect(self._on_status)

    # ---- Paint visible border/outline ----

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        # Fill background
        painter.setBrush(QColor(30, 30, 46, 230))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(self.rect(), 12, 12)
        # Draw border outline
        pen = QPen(QColor(137, 180, 250, 120))
        pen.setWidth(2)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        r = self.rect().adjusted(1, 1, -1, -1)
        painter.drawRoundedRect(r, 12, 12)
        painter.end()

    # ---- Event filter for drag handle & title ----

    def eventFilter(self, obj, event):
        if obj in (self.drag_handle, self.title_label):
            if event.type() == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                self._drag_pos = event.globalPosition().toPoint()
                self._resize_dir = "move"
                return True
            if event.type() == QEvent.Type.MouseMove and self._drag_pos is not None and self._resize_dir == "move":
                delta = event.globalPosition().toPoint() - self._drag_pos
                self._drag_pos = event.globalPosition().toPoint()
                self.move(self.pos() + delta)
                return True
            if event.type() == QEvent.Type.MouseButtonRelease:
                self._drag_pos = None
                self._resize_dir = None
                return True
        return super().eventFilter(obj, event)

    # ---- Thread-safe public API ----

    def append_text(self, html):
        self.sig_append.emit(html)

    def set_status(self, text):
        self.sig_status.emit(text)

    def set_voice_active(self, active):
        self.btn_voice.setProperty("active", active)
        self.btn_voice.setText("Stop Voice Listen" if active else "Start Voice Listen")
        self._refresh_style(self.btn_voice)

    def set_capture_active(self, active):
        self.btn_capture.setProperty("active", active)
        self.btn_capture.setText("Stop Screen Capture" if active else "Start Screen Capture")
        self._refresh_style(self.btn_capture)

    # ---- Internal slots ----

    def _on_append(self, html):
        self.output.append(html)
        sb = self.output.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _on_status(self, text):
        self.status_label.setText(text)

    def _auto_hide_from_capture(self):
        """Auto-hide from screen sharing on startup."""
        hwnd = int(self.winId())
        success = exclude_from_capture(hwnd)
        if success:
            self._hidden_from_capture = True
            self.hide_btn.setText("Show in Share")

    def _toggle_capture_hide(self):
        hwnd = int(self.winId())
        if self._hidden_from_capture:
            ctypes.windll.user32.SetWindowDisplayAffinity(
                ctypes.c_void_p(hwnd), 0x00000000
            )
            self._hidden_from_capture = False
            self.hide_btn.setText("Hide from Share")
            self.status_label.setText("Visible to screen sharing")
        else:
            success = exclude_from_capture(hwnd)
            if success:
                self._hidden_from_capture = True
                self.hide_btn.setText("Show in Share")
                self.status_label.setText("Hidden from screen sharing")
            else:
                self.status_label.setText("Could not hide - not supported on this Windows version")

    def _on_opacity_changed(self, value):
        self.setWindowOpacity(value / 100.0)

    def _refresh_style(self, widget):
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    # ---- Resize from edges/corners ----

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position()
            d = self._hit_border(int(pos.x()), int(pos.y()))
            if d:
                self._drag_pos = event.globalPosition().toPoint()
                self._resize_dir = d
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton and self._drag_pos is not None and self._resize_dir:
            delta = event.globalPosition().toPoint() - self._drag_pos
            self._drag_pos = event.globalPosition().toPoint()
            d = self._resize_dir
            geo = self.geometry()
            if "left" in d:
                geo.setLeft(geo.left() + delta.x())
            if "right" in d:
                geo.setRight(geo.right() + delta.x())
            if "top" in d:
                geo.setTop(geo.top() + delta.y())
            if "bottom" in d:
                geo.setBottom(geo.bottom() + delta.y())
            if geo.width() >= self.minimumWidth() and geo.height() >= self.minimumHeight():
                self.setGeometry(geo)
        else:
            # Update cursor on hover over border
            pos = event.position()
            d = self._hit_border(int(pos.x()), int(pos.y()))
            cursors = {
                "left": Qt.CursorShape.SizeHorCursor,
                "right": Qt.CursorShape.SizeHorCursor,
                "top": Qt.CursorShape.SizeVerCursor,
                "bottom": Qt.CursorShape.SizeVerCursor,
                "top-left": Qt.CursorShape.SizeFDiagCursor,
                "bottom-right": Qt.CursorShape.SizeFDiagCursor,
                "top-right": Qt.CursorShape.SizeBDiagCursor,
                "bottom-left": Qt.CursorShape.SizeBDiagCursor,
            }
            if d:
                self.setCursor(cursors.get(d, Qt.CursorShape.ArrowCursor))
            else:
                self.unsetCursor()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._drag_pos = None
        self._resize_dir = None
        super().mouseReleaseEvent(event)

    def _hit_border(self, x, y):
        """Return resize direction if cursor is in the border area, else None."""
        w, h, b = self.width(), self.height(), self.BORDER
        on_left = x < b
        on_right = x > w - b
        on_top = y < b
        on_bottom = y > h - b
        if on_left and on_top:
            return "top-left"
        if on_right and on_top:
            return "top-right"
        if on_left and on_bottom:
            return "bottom-left"
        if on_right and on_bottom:
            return "bottom-right"
        if on_left:
            return "left"
        if on_right:
            return "right"
        if on_top:
            return "top"
        if on_bottom:
            return "bottom"
        return None
