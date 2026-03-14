"""Audio listener module - captures system audio + mic, transcribes via OpenAI Whisper API or local fallback."""

import io
import os
import re
import threading
import queue
import collections

import numpy as np


# Common Whisper hallucinations
_HALLUCINATION_PATTERNS = [
    r"^i'?m sorry",
    r"^thank you",
    r"^thanks for watching",
    r"^please subscribe",
    r"^bye[\.\s]",
    r"^the end\.?$",
    r"^music$",
    r"^applause$",
    r"^laughter$",
    r"^\[.*\]$",
    r"^\.{2,}",
]
_HALLUCINATION_RE = re.compile("|".join(_HALLUCINATION_PATTERNS), re.IGNORECASE)


class AudioListener:
    """Records system audio (loopback) AND microphone simultaneously.

    Transcription backends (auto-selected):
    1. OpenAI Whisper API (if OPENAI_API_KEY set) - fast, accurate, cloud-based
    2. Local faster-whisper (fallback) - slower, runs on CPU

    Architecture:
    - Capture threads push small audio frames into ring buffers
    - Transcription worker pulls chunks and sends to Whisper
    - Results are queued for the UI to consume
    """

    SILENCE_THRESHOLD = 0.008

    def __init__(self, model_size="base", sample_rate=16000, chunk_seconds=4,
                 overlap_seconds=1):
        self._model_size = model_size
        self._sample_rate = sample_rate
        self._chunk_seconds = chunk_seconds
        self._overlap_seconds = overlap_seconds

        self._local_model = None
        self._model_lock = threading.Lock()
        self._threads = []
        self._stop = threading.Event()
        self._queue = queue.Queue()

        # Check if we can use OpenAI Whisper API
        self._openai_client = None
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if api_key:
            try:
                from openai import OpenAI
                self._openai_client = OpenAI(api_key=api_key)
                print("[INFO] Using OpenAI Whisper API for transcription (fast + accurate)")
            except Exception:
                self._openai_client = None

        if not self._openai_client:
            print("[INFO] Using local Whisper model for transcription (slower)")

        # Audio buffers
        self._system_buf = _AudioBuffer(sample_rate, chunk_seconds, overlap_seconds)
        self._mic_buf = _AudioBuffer(sample_rate, chunk_seconds, overlap_seconds)

    @property
    def backend(self):
        return "OpenAI API" if self._openai_client else "Local"

    # -- Public API --

    def start(self):
        if self._threads:
            return
        # Only load local model if no API key
        if not self._openai_client:
            self._load_local_model()
        self._stop.clear()

        t1 = threading.Thread(target=self._loop_system, daemon=True, name="system-audio")
        t1.start()
        self._threads.append(t1)

        t2 = threading.Thread(target=self._loop_mic, daemon=True, name="mic-audio")
        t2.start()
        self._threads.append(t2)

        t3 = threading.Thread(target=self._transcription_worker, daemon=True, name="transcriber")
        t3.start()
        self._threads.append(t3)

    def stop(self):
        self._stop.set()
        for t in self._threads:
            t.join(timeout=3)
        self._threads.clear()

    def get_transcripts(self):
        texts = []
        while not self._queue.empty():
            try:
                texts.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return texts

    @property
    def is_running(self):
        return any(t.is_alive() for t in self._threads)

    # -- Model loading --

    def _load_local_model(self):
        if self._local_model is None:
            from faster_whisper import WhisperModel
            self._local_model = WhisperModel(
                self._model_size, device="cpu", compute_type="int8"
            )

    # -- Transcription --

    def _is_hallucination(self, text):
        cleaned = text.strip().lower()
        if len(cleaned) < 2:
            return True
        if _HALLUCINATION_RE.search(cleaned):
            return True
        words = cleaned.split()
        if len(words) >= 4:
            half = len(words) // 2
            if words[:half] == words[half:2 * half]:
                return True
        return False

    def _transcribe(self, wave, source_tag):
        rms = np.sqrt(np.mean(wave ** 2))
        if rms < self.SILENCE_THRESHOLD:
            return

        if self._openai_client:
            text = self._transcribe_api(wave)
        else:
            text = self._transcribe_local(wave)

        if text and not self._is_hallucination(text):
            self._queue.put(f"[{source_tag}] {text}")

    def _transcribe_api(self, wave):
        """Transcribe using OpenAI Whisper API - fast and accurate."""
        try:
            # Convert float32 numpy array to WAV bytes
            wav_bytes = self._wave_to_wav(wave)
            audio_file = io.BytesIO(wav_bytes)
            audio_file.name = "audio.wav"

            result = self._openai_client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                language="en",
                response_format="text",
            )
            return result.strip() if result else ""
        except Exception as ex:
            print(f"[WARN] Whisper API error: {ex}")
            # Fallback to local if API fails
            if self._local_model is None:
                try:
                    self._load_local_model()
                except Exception:
                    return ""
            return self._transcribe_local(wave)

    def _transcribe_local(self, wave):
        """Transcribe using local faster-whisper model."""
        with self._model_lock:
            segments, _ = self._local_model.transcribe(
                wave,
                beam_size=1,
                vad_filter=True,
                vad_parameters=dict(
                    min_silence_duration_ms=300,
                    speech_pad_ms=200,
                    threshold=0.3,
                ),
                language="en",
                condition_on_previous_text=False,
            )
            parts = []
            for seg in segments:
                seg_text = seg.text.strip()
                if seg_text:
                    parts.append(seg_text)
            return " ".join(parts)

    def _wave_to_wav(self, wave):
        """Convert float32 numpy array to 16-bit PCM WAV bytes."""
        import struct
        # Convert to 16-bit PCM
        pcm = (wave * 32767).astype(np.int16)
        num_samples = len(pcm)
        data_size = num_samples * 2  # 16-bit = 2 bytes per sample

        # Build WAV header
        header = struct.pack('<4sI4s', b'RIFF', 36 + data_size, b'WAVE')
        fmt = struct.pack('<4sIHHIIHH', b'fmt ', 16, 1, 1,
                          self._sample_rate, self._sample_rate * 2, 2, 16)
        data_header = struct.pack('<4sI', b'data', data_size)

        return header + fmt + data_header + pcm.tobytes()

    # -- Transcription worker --

    def _transcription_worker(self):
        while not self._stop.is_set():
            did_work = False

            sys_chunk = self._system_buf.get_chunk()
            if sys_chunk is not None:
                self._transcribe(sys_chunk, "Others")
                did_work = True

            mic_chunk = self._mic_buf.get_chunk()
            if mic_chunk is not None:
                self._transcribe(mic_chunk, "You")
                did_work = True

            if not did_work:
                self._stop.wait(0.1)

    # -- System audio (WASAPI loopback) --

    def _loop_system(self):
        try:
            import pyaudiowpatch as pyaudio
        except ImportError:
            return

        try:
            p = pyaudio.PyAudio()
            wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_speakers = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])

            loopback_dev = None
            speaker_prefix = default_speakers["name"].split(" (")[0]
            for i in range(p.get_device_count()):
                dev = p.get_device_info_by_index(i)
                if dev.get("isLoopbackDevice") and dev["name"].startswith(speaker_prefix):
                    loopback_dev = dev
                    break

            if loopback_dev is None:
                p.terminate()
                return

            channels = int(loopback_dev["maxInputChannels"])
            rate = int(loopback_dev["defaultSampleRate"])
            small_chunk = int(0.5 * rate)

            stream = p.open(
                format=pyaudio.paFloat32,
                channels=channels,
                rate=rate,
                input=True,
                input_device_index=int(loopback_dev["index"]),
                frames_per_buffer=small_chunk,
            )

            while not self._stop.is_set():
                try:
                    data = stream.read(small_chunk, exception_on_overflow=False)
                    audio = np.frombuffer(data, dtype=np.float32)

                    if channels > 1:
                        audio = audio.reshape(-1, channels)
                        wave = np.mean(audio, axis=1)
                    else:
                        wave = audio

                    if rate != self._sample_rate:
                        wave = self._resample(wave, rate, self._sample_rate)

                    self._system_buf.add(wave)

                except Exception:
                    if self._stop.is_set():
                        break

            stream.stop_stream()
            stream.close()
            p.terminate()

        except Exception:
            pass

    # -- Microphone --

    def _loop_mic(self):
        import sounddevice as sd

        small_chunk = int(0.5 * self._sample_rate)

        while not self._stop.is_set():
            try:
                audio = sd.rec(
                    small_chunk,
                    samplerate=self._sample_rate,
                    channels=1,
                    dtype="float32",
                    blocking=True,
                )
                if self._stop.is_set():
                    break

                wave = np.squeeze(audio)
                self._mic_buf.add(wave)

            except Exception:
                if self._stop.is_set():
                    break

    @staticmethod
    def _resample(audio, from_rate, to_rate):
        if from_rate == to_rate:
            return audio
        duration = len(audio) / from_rate
        target_len = int(duration * to_rate)
        indices = np.linspace(0, len(audio) - 1, target_len)
        return np.interp(indices, np.arange(len(audio)), audio).astype(np.float32)


class _AudioBuffer:
    """Thread-safe ring buffer with overlapping chunks."""

    def __init__(self, sample_rate, chunk_seconds, overlap_seconds):
        self._chunk_size = int(chunk_seconds * sample_rate)
        self._overlap_size = int(overlap_seconds * sample_rate)
        self._step_size = self._chunk_size - self._overlap_size
        self._lock = threading.Lock()
        self._buf = collections.deque()
        self._total_samples = 0

    def add(self, samples):
        with self._lock:
            self._buf.append(samples)
            self._total_samples += len(samples)

    def get_chunk(self):
        with self._lock:
            if self._total_samples < self._chunk_size:
                return None

            combined = np.concatenate(list(self._buf))
            chunk = combined[:self._chunk_size]
            remaining = combined[self._step_size:]
            self._buf.clear()
            self._buf.append(remaining)
            self._total_samples = len(remaining)

        return chunk
