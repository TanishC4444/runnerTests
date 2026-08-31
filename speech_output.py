"""Interruptible macOS text-to-speech for assistant replies."""

from __future__ import annotations

import re
import shutil
import subprocess
import threading


def clean_for_speech(text: str, limit: int = 1800) -> str:
    """Remove formatting and make URLs tolerable for a speech engine."""
    value = re.sub(r"\[([^\]]+)\]\(https?://[^)]+\)", r"\1", str(text))
    value = re.sub(r"https?://\S+", " link ", value)
    value = re.sub(r"```.*?```", " code block ", value, flags=re.DOTALL)
    value = re.sub(r"[`*_#>|]", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    if len(value) > limit:
        value = value[:limit].rsplit(" ", 1)[0] + ". Response shortened for speech."
    return value


class SpeechOutput:
    """Speak asynchronously with `say`; a new request stops current speech."""

    def __init__(self, enabled: bool = True, voice: str = "", rate: int = 195):
        self.available = shutil.which("say") is not None
        self.enabled = bool(enabled and self.available)
        self.voice = voice.strip()
        self.rate = max(100, min(int(rate), 350))
        self.process: subprocess.Popen | None = None
        self.lock = threading.RLock()

    def speak(self, text: str) -> bool:
        spoken = clean_for_speech(text)
        with self.lock:
            self.stop()
            if not self.enabled or not spoken:
                return False
            command = ["say", "-r", str(self.rate)]
            if self.voice:
                command.extend(["-v", self.voice])
            command.append(spoken)
            self.process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True

    def stop(self) -> None:
        with self.lock:
            if self.process and self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    self.process.kill()
            self.process = None

    def set_enabled(self, enabled: bool) -> None:
        if not enabled:
            self.stop()
        self.enabled = bool(enabled and self.available)

    def status(self) -> dict:
        with self.lock:
            playing = bool(self.process and self.process.poll() is None)
        return {
            "available": self.available,
            "enabled": self.enabled,
            "playing": playing,
            "engine": "macOS say" if self.available else "unavailable",
            "voice": self.voice or "system default",
            "rate": self.rate,
        }

    def close(self) -> None:
        self.stop()
