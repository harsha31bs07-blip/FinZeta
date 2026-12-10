"""Indian-language voice through Gnani (Vachana API): Timbre text-to-speech for Listen, Prisma speech-to-text for
spoken feed items. The key stays on the server (env GNANI_API_KEY); without it both endpoints answer 503 and the page
falls back to the browser's own voice. Guards: fixed languages, length caps, a per-visitor rate limit, a daily
character/clip budget, one request per second to Gnani, and a cache so a repeated Listen costs nothing."""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import OrderedDict, deque

import requests

BASE = "https://api.vachana.ai"
TTS_MODEL, STT_MODEL = "timbre-v3.0", "prisma-v3.0"
# One voice that the docs recommend for English, Tamil and Kannada (every Timbre v3.0 voice speaks all ten languages).
VOICE = "Sunaina"
LANGS = {"en-IN", "hi-IN", "ta-IN", "kn-IN"}
STT_LANGS = LANGS | {"indic-auto"}
MAX_TEXT = 2000  # Gnani allows 2,048 characters a request
MAX_AUDIO = 1_200_000  # 30 s of 16 kHz mono 16-bit WAV is ~960 KB
DAILY_CHARS = 300_000  # about Rs 540 of TTS at Rs 18 per 10,000 characters
DAILY_CLIPS = 600  # speech-to-text requests a day (each at most 30 s)
PER_VISITOR = (20, 600)  # uncached requests per visitor per 10 minutes


class VoiceError(Exception):
    """A request the voice service refused or could not serve; `status` is the HTTP code to return."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class Voice:
    """Thread-safe Gnani client with the guards above. `post` is injectable for tests."""

    def __init__(self, key: str | None = None, post=None, clock=time.monotonic):
        self.key = key if key is not None else os.environ.get("GNANI_API_KEY", "").strip()
        self.post = post or requests.post
        self.clock = clock
        self.cache: OrderedDict[str, bytes] = OrderedDict()
        self.visits: dict[str, deque] = {}
        self.day, self.chars, self.clips = "", 0, 0
        self.lock = threading.Lock()  # guards the counters and the cache
        self.wire = threading.Lock()  # one request to Gnani at a time, at most one a second
        self.last = 0.0

    @property
    def enabled(self) -> bool:
        """True when a Gnani key is configured."""
        return bool(self.key)

    def _admit(self, visitor: str, chars: int = 0, clip: bool = False) -> None:
        """Check and count the per-visitor and daily limits (raises VoiceError(429) when one is spent)."""
        today = time.strftime("%Y-%m-%d", time.gmtime())
        with self.lock:
            if today != self.day:
                self.day, self.chars, self.clips = today, 0, 0
            if self.chars + chars > DAILY_CHARS or (clip and self.clips >= DAILY_CLIPS):
                raise VoiceError(429, "Today's voice budget is spent. The browser's own voice is used instead.")
            hits, now = self.visits.setdefault(visitor, deque()), self.clock()
            while hits and now - hits[0] > PER_VISITOR[1]:
                hits.popleft()
            if len(hits) >= PER_VISITOR[0]:
                raise VoiceError(429, "Too many voice requests from this browser. Try again in a few minutes.")
            hits.append(now)
            self.chars += chars
            self.clips += int(clip)

    def _call(self, path: str, **kwargs) -> requests.Response:
        """POST to Gnani, paced to one request a second (the free tier's limit)."""
        with self.wire:
            wait = self.last + 1.05 - self.clock()
            if wait > 0:
                time.sleep(wait)
            try:
                r = self.post(f"{BASE}{path}", headers={"X-API-Key-ID": self.key}, timeout=45, **kwargs)
            except requests.RequestException as e:
                raise VoiceError(502, "The voice service did not answer.") from e
            finally:
                self.last = self.clock()
        if r.status_code != 200:
            raise VoiceError(502, f"The voice service refused the request ({r.status_code}).")
        return r

    def speak(self, text: str, lang: str, visitor: str) -> bytes:
        """MP3 of `text` read in `lang` by Gnani Timbre; cached by language and text."""
        if not self.enabled:
            raise VoiceError(503, "Gnani voice is not configured on this server.")
        text = " ".join(str(text or "").split())
        if lang not in LANGS:
            raise VoiceError(400, "Unsupported language.")
        if not 1 <= len(text) <= MAX_TEXT:
            raise VoiceError(400, f"Text must be 1 to {MAX_TEXT} characters.")
        key = hashlib.sha256(f"{lang}\n{text}".encode()).hexdigest()
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
        self._admit(visitor, chars=len(text))
        body = {
            "text": text,
            "model": TTS_MODEL,
            "voice": VOICE,
            "language": lang,
            "audio_config": {"container": "mp3", "sample_rate": 24000, "num_channels": 1, "bitrate": "64k"},
        }
        audio = self._call("/api/v1/tts/inference", json=body).content
        if len(audio) < 100:
            raise VoiceError(502, "The voice service returned no audio.")
        with self.lock:
            self.cache[key] = audio
            while len(self.cache) > 300:
                self.cache.popitem(last=False)
        return audio

    def transcribe(self, audio: bytes, lang: str, visitor: str) -> dict:
        """Text of a short WAV clip (at most 30 s) by Gnani Prisma; the audio is not stored."""
        if not self.enabled:
            raise VoiceError(503, "Gnani voice is not configured on this server.")
        if lang not in STT_LANGS:
            raise VoiceError(400, "Unsupported language.")
        if not 1000 <= len(audio) <= MAX_AUDIO or audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
            raise VoiceError(400, "Send a WAV clip of at most 30 seconds.")
        self._admit(visitor, clip=True)
        r = self._call(
            "/stt/v3",
            files={"audio_file": ("speech.wav", audio, "audio/wav")},
            data={"language_code": lang, "model": STT_MODEL},
        )
        try:
            out = r.json()
        except ValueError as e:
            raise VoiceError(502, "The voice service sent an unreadable answer.") from e
        text = " ".join(str(out.get("transcript") or "").split())
        if not text:
            raise VoiceError(422, "No speech was recognised. Try again a little closer to the microphone.")
        return {"text": text[:6000], "language": out.get("detected_language_code") or lang}
