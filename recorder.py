from __future__ import annotations

import threading
from typing import Optional

import numpy as np
import sounddevice as sd
from PySide6.QtCore import QObject, Signal


class RecorderEngine(QObject):
    state_changed = Signal(bool, bool)
    error_occurred = Signal(str)

    def __init__(self, sample_rate: int = 44100, channels: int = 1) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.channels = channels
        self._stream: Optional[sd.InputStream] = None
        self._chunks: list[bytes] = []
        self._lock = threading.Lock()
        self._is_recording = False
        self._is_paused = False

    @property
    def is_recording(self) -> bool:
        return self._is_recording

    @property
    def is_paused(self) -> bool:
        return self._is_paused

    def start(self) -> None:
        if self._is_recording:
            return

        self._chunks = []
        self._is_recording = True
        self._is_paused = False

        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="int16",
                callback=self._audio_callback,
            )
            self._stream.start()
            self.state_changed.emit(True, False)
        except Exception as exc:
            self._is_recording = False
            self._is_paused = False
            self._stream = None
            self.error_occurred.emit(f"마이크를 시작할 수 없습니다: {exc}")

    def toggle_pause(self) -> None:
        if not self._is_recording:
            return
        self._is_paused = not self._is_paused
        self.state_changed.emit(self._is_recording, self._is_paused)

    def stop(self) -> np.ndarray:
        if not self._is_recording:
            return np.array([], dtype=np.int16)

        self._is_recording = False
        self._is_paused = False

        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as exc:
                self.error_occurred.emit(f"마이크 정지 중 오류가 발생했습니다: {exc}")
            finally:
                self._stream = None

        with self._lock:
            data = b"".join(self._chunks)
            self._chunks = []

        self.state_changed.emit(False, False)

        if not data:
            return np.array([], dtype=np.int16)
        return np.frombuffer(data, dtype=np.int16).copy()

    def _audio_callback(self, indata, frames, time, status) -> None:
        if status:
            self.error_occurred.emit(str(status))

        if not self._is_recording or self._is_paused:
            return

        with self._lock:
            self._chunks.append(bytes(indata.copy()))
