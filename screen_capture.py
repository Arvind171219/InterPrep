"""Screen capture module - grabs primary monitor screenshots at intervals."""

import threading

import cv2
import numpy as np
import mss


class ScreenCapture:
    """Captures the primary monitor and downscales for fast OCR.

    - Runs in a background thread
    - Downscales to 960px width to reduce OCR processing time
    - Thread-safe frame access via lock
    """

    MAX_WIDTH = 960

    def __init__(self, interval_seconds=3):
        self._interval = interval_seconds
        self._thread = None
        self._stop = threading.Event()
        self._frame = None
        self._lock = threading.Lock()

    # -- Public API --

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
            self._thread = None
        with self._lock:
            self._frame = None

    def get_latest_frame(self):
        with self._lock:
            return self._frame

    @property
    def is_running(self):
        return self._thread is not None and self._thread.is_alive()

    # -- Internal --

    def _loop(self):
        with mss.mss() as sct:
            monitor = sct.monitors[1]
            while not self._stop.is_set():
                try:
                    raw = np.array(sct.grab(monitor))
                    img = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
                    img = self._downscale(img)
                    with self._lock:
                        self._frame = img
                except Exception:
                    pass
                self._stop.wait(timeout=self._interval)

    def _downscale(self, img):
        h, w = img.shape[:2]
        if w > self.MAX_WIDTH:
            scale = self.MAX_WIDTH / w
            img = cv2.resize(img, (self.MAX_WIDTH, int(h * scale)), interpolation=cv2.INTER_AREA)
        return img
