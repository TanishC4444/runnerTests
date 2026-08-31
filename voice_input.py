"""Offline microphone-to-text input using the bundled Vosk model."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import pyaudio
import webrtcvad
from vosk import KaldiRecognizer, Model, SetLogLevel


SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000


class VoiceInputError(RuntimeError):
    pass


class VoiceInput:
    """Capture one utterance at a time and return its English transcript."""

    def __init__(self, model_path: str | Path = "model", silence_ms: int = 750, max_seconds: int = 30):
        path = Path(model_path)
        if not path.exists():
            raise VoiceInputError(f"Speech model not found at {path}")
        SetLogLevel(-1)
        self.model = Model(str(path))
        self.vad = webrtcvad.Vad(2)
        self.silence_frames = max(1, silence_ms // FRAME_MS)
        self.max_frames = max(1, max_seconds * 1000 // FRAME_MS)
        self.audio = pyaudio.PyAudio()

    def close(self) -> None:
        self.audio.terminate()

    def listen(self) -> str:
        """Wait for speech, stop after a natural pause, and transcribe it."""
        recognizer = KaldiRecognizer(self.model, SAMPLE_RATE)
        pre_roll: deque[bytes] = deque(maxlen=8)
        started = False
        quiet = 0
        captured = 0
        stream = None
        try:
            stream = self.audio.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=SAMPLE_RATE,
                input=True,
                frames_per_buffer=FRAME_SAMPLES,
            )
            while captured < self.max_frames:
                frame = stream.read(FRAME_SAMPLES, exception_on_overflow=False)
                speaking = self.vad.is_speech(frame, SAMPLE_RATE)
                if not started:
                    pre_roll.append(frame)
                    if not speaking:
                        continue
                    started = True
                    for buffered in pre_roll:
                        recognizer.AcceptWaveform(buffered)
                else:
                    recognizer.AcceptWaveform(frame)
                captured += 1
                quiet = 0 if speaking else quiet + 1
                if started and quiet >= self.silence_frames:
                    break
        except OSError as error:
            raise VoiceInputError(f"Could not use the microphone: {error}") from error
        finally:
            if stream is not None:
                stream.stop_stream()
                stream.close()

        if not started:
            return ""
        result = json.loads(recognizer.FinalResult())
        return str(result.get("text", "")).strip()
