"""InterPrep - Local AI Desktop Assistant for Technical Interviews.

Combines real-time voice transcription + screen OCR to generate
concise coding answers via a local Ollama LLM. 100% offline and free.
"""

import os
import sys
import threading
import time

# Load .env file
from pathlib import Path
_env_path = Path(__file__).parent / ".env"
if _env_path.exists():
    for line in _env_path.read_text().strip().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

# Fix Windows DLL loading for PyTorch before any torch-dependent import
if sys.platform == "win32":
    try:
        import importlib.util
        import ctypes
        spec = importlib.util.find_spec("torch")
        if spec and spec.origin:
            torch_lib = os.path.join(os.path.dirname(spec.origin), "lib")
            if os.path.isdir(torch_lib):
                os.add_dll_directory(torch_lib)
                os.environ["PATH"] = torch_lib + os.pathsep + os.environ.get("PATH", "")
                # Preload critical DLLs in dependency order to avoid init failures
                for _dll in ("libiomp5md.dll", "uv.dll", "c10.dll",
                             "torch_global_deps.dll", "torch_cpu.dll", "torch.dll"):
                    _path = os.path.join(torch_lib, _dll)
                    if os.path.isfile(_path):
                        try:
                            ctypes.CDLL(_path)
                        except OSError:
                            pass
    except Exception:
        pass

# Only import PyQt and UI immediately - everything else is deferred
from PyQt6.QtWidgets import QApplication
from overlay_ui import OverlayUI


class AssistantController:
    """Main controller - wires audio, screen, OCR, LLM, and UI together.

    UI appears instantly. Heavy modules (Whisper, OCR, LLM) load in the
    background so the window is responsive from the start.
    """

    def __init__(self):
        # UI first - show window immediately
        self.app = QApplication(sys.argv)
        self.ui = OverlayUI()
        self.ui.btn_voice.clicked.connect(self._toggle_voice)
        self.ui.btn_capture.clicked.connect(self._toggle_capture)
        self.ui.set_status("Starting up...")

        # State
        self._voice_on = False
        self._capture_on = False
        self._generating = False
        self._stop = threading.Event()
        self._transcript_buf = []
        self._prev_screen_text = ""

        # Modules loaded in background
        self.audio = None
        self.capture = None
        self.ocr = None
        self.llm = None
        self._ready = threading.Event()

        # Load heavy modules in background
        threading.Thread(target=self._init_modules, daemon=True).start()
        # Background worker
        threading.Thread(target=self._worker, daemon=True).start()

    def _init_modules(self):
        """Load all heavy modules in background so UI stays responsive."""
        from audio_listener import AudioListener
        from screen_capture import ScreenCapture
        from ocr_reader import OCRReader
        from llm_agent import LLMAgent

        self.audio = AudioListener(model_size="base")
        self.capture = ScreenCapture(interval_seconds=3)
        self.ocr = OCRReader(languages=["en"])
        self.llm = LLMAgent(model="llama3.2")

        # Preload local Whisper model only if not using API
        if not self.audio._openai_client:
            self.ui.set_status("Loading Whisper model (one-time)...")
            self.audio._load_local_model()

        self._ready.set()
        backend = self.audio.backend
        self.ui.set_status(f"Ready ({backend} transcription) - Click a button to start")

    # ---- Button handlers ----

    def _toggle_voice(self):
        if not self._ready.is_set():
            self.ui.set_status("Still loading modules, please wait...")
            return

        if self._voice_on:
            self.audio.stop()
            self._voice_on = False
            self.ui.set_voice_active(False)
            self._refresh_status()
        else:
            self.ui.set_status("Loading Whisper model...")
            self.ui.btn_voice.setEnabled(False)
            threading.Thread(target=self._start_voice_async, daemon=True).start()

    def _start_voice_async(self):
        """Load Whisper model and start audio in a background thread."""
        try:
            self.audio.start()
            self._voice_on = True
        except Exception as e:
            self.ui.append_text(
                f'<div style="color:#f38ba8;padding:6px;">'
                f'[Error] Could not start voice: {e}</div>'
            )
        self.ui.btn_voice.setEnabled(True)
        self.ui.set_voice_active(self._voice_on)
        self._refresh_status()

    def _toggle_capture(self):
        if not self._ready.is_set():
            self.ui.set_status("Still loading modules, please wait...")
            return

        if self._capture_on:
            self.capture.stop()
            self._capture_on = False
        else:
            self.capture.start()
            self._capture_on = True
        self.ui.set_capture_active(self._capture_on)
        self._refresh_status()

    # ---- Status bar ----

    def _refresh_status(self):
        parts = []
        if self._voice_on:
            parts.append("Voice ON")
        if self._capture_on:
            parts.append("Screen ON")
        if self._generating:
            parts.append("Generating...")
        self.ui.set_status(" | ".join(parts) if parts else "Ready - Click a button to start")

    # ---- Real-time transcript display ----

    def _worker(self):
        """Fast loop: show transcripts instantly, trigger LLM after a pause."""
        # Wait for modules to load before starting the loop
        self._ready.wait()

        last_input_time = 0
        llm_pending = False

        while not self._stop.is_set():
            time.sleep(0.3)  # check every 300ms for near real-time

            # Show new transcripts immediately
            if self._voice_on:
                new_texts = self.audio.get_transcripts()
                for text in new_texts:
                    self._transcript_buf.append(text)
                    self._show_transcript(text)
                    last_input_time = time.time()
                    llm_pending = True

            # Collect screen text
            new_screen, screen_text = self._collect_screen()
            if new_screen:
                last_input_time = time.time()
                llm_pending = True

            # After 2s of silence and we have pending input, generate answer
            if (llm_pending and not self._generating
                    and time.time() - last_input_time > 2
                    and self._transcript_buf):
                llm_pending = False
                transcript = " ".join(self._transcript_buf).strip()
                self._transcript_buf.clear()
                if transcript or screen_text:
                    self._generating = True
                    self._refresh_status()
                    threading.Thread(
                        target=self._run_llm, args=(transcript, screen_text),
                        daemon=True
                    ).start()

    def _run_llm(self, transcript, screen_text):
        """Run LLM in separate thread so transcripts keep flowing."""
        try:
            answer = self.llm.generate_answer(transcript, screen_text)
            self._show_answer(answer)
        finally:
            self._generating = False
            self._refresh_status()

    def _collect_screen(self):
        if not self._capture_on:
            return False, ""
        frame = self.capture.get_latest_frame()
        if frame is None:
            return False, ""
        try:
            text = self.ocr.read_text(frame)
        except Exception:
            return False, ""
        if text and text != self._prev_screen_text:
            self._prev_screen_text = text
            return True, text
        return False, self._prev_screen_text

    # ---- Display helpers ----

    def _show_transcript(self, text):
        """Show a single transcript line immediately in the UI."""
        if "[Others]" in text:
            color = "#f9e2af"  # yellow for others
            label = "Others"
        else:
            color = "#89b4fa"  # blue for you
            label = "You"
        clean = text.replace("[Others] ", "").replace("[You] ", "")
        self.ui.append_text(
            f'<div style="padding:3px 6px;border-left:3px solid {color};">'
            f'<b style="color:{color};">{label}:</b> {clean}</div>'
        )

    def _show_answer(self, answer):
        html = answer.replace("\n", "<br>")
        html = html.replace(
            "```java",
            '<pre style="background:#181825;padding:8px;border-radius:6px;'
            'color:#a6e3a1;font-family:Consolas,monospace;font-size:12px;">'
        )
        html = html.replace("```", "</pre>")
        self.ui.append_text(
            f'<div style="margin:4px 0 12px 0;padding:8px;background:#11111b;'
            f'border-radius:8px;color:#cdd6f4;">{html}</div>'
        )

    # ---- Entry point ----

    def run(self):
        self.ui.show()
        exit_code = self.app.exec()
        self._stop.set()
        if self.audio:
            self.audio.stop()
        if self.capture:
            self.capture.stop()
        sys.exit(exit_code)


if __name__ == "__main__":
    AssistantController().run()
