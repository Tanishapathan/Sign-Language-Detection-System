import logging
import queue
import sys
import threading
from typing import Optional

logger = logging.getLogger(__name__)


class TTSEngine:
    def __init__(self, rate: int = 165, volume: float = 1.0) -> None:
        self.rate = rate
        self.volume = max(0.0, min(1.0, volume))
        self.enabled = True
        self.backend = "none"
        self._queue: queue.Queue[Optional[str]] = queue.Queue()
        self._available = False
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        self._ready.wait(timeout=3.0)

    @property
    def available(self) -> bool:
        return self._available

    def _init_sapi(self):
        import pythoncom
        import win32com.client

        pythoncom.CoInitialize()
        voice = win32com.client.Dispatch("SAPI.SpVoice")
        voice.Volume = int(round(self.volume * 100))
        voice.Rate = max(-10, min(10, int(round((self.rate - 175) / 15))))
        return voice

    def _init_pyttsx3(self):
        import pyttsx3

        engine = pyttsx3.init()
        engine.setProperty("rate", self.rate)
        engine.setProperty("volume", self.volume)
        return engine

    def _worker(self) -> None:
        engine = None
        com_initialized = False

        if sys.platform == "win32":
            try:
                engine = self._init_sapi()
                com_initialized = True
                self.backend = "sapi5"
                self._available = True
            except Exception as exc:
                logger.warning("SAPI5 init failed (%s); falling back to pyttsx3", exc)

        if not self._available:
            try:
                engine = self._init_pyttsx3()
                self.backend = "pyttsx3"
                self._available = True
            except Exception as exc:
                logger.warning("TTS unavailable: %s", exc)
                self._available = False

        self._ready.set()
        if not self._available or engine is None:
            if com_initialized:
                self._uninitialize_com()
            return

        logger.info("TTS initialized (%s)", self.backend)
        try:
            while True:
                text = self._queue.get()
                if text is None:
                    break
                try:
                    if self.backend == "sapi5":
                        engine.Speak(text, 0)
                    else:
                        engine.say(text)
                        engine.runAndWait()
                except Exception as exc:
                    logger.warning("TTS speak failed for %r: %s", text, exc)
        finally:
            if com_initialized:
                self._uninitialize_com()

    @staticmethod
    def _uninitialize_com() -> None:
        try:
            import pythoncom

            pythoncom.CoUninitialize()
        except Exception:
            pass

    def speak(self, text: str) -> None:
        cleaned = text.strip()
        if cleaned and self.enabled and self._available:
            self._queue.put(cleaned)

    def stop(self) -> None:
        self._queue.put(None)
