"""Gnani voice: guards, cache, fallback signals and the two routes (no network: the HTTP call is faked)."""

import struct

import pytest
from fastapi.testclient import TestClient

from desk import app as app_module
from desk import voice
from desk.voice import Voice, VoiceError


class Fake:
    """Stands in for requests.post and records each call."""

    def __init__(self, status=200, content=b"ID3" + b"\0" * 400, payload=None):
        self.calls, self.status, self.content, self.payload = [], status, content, payload or {}

    def __call__(self, url, headers=None, timeout=None, **kw):
        self.calls.append((url, headers, kw))
        fake = self

        class R:
            status_code = fake.status
            content = fake.content

            @staticmethod
            def json():
                return fake.payload

        return R()


def wav(seconds=1.0, rate=16000) -> bytes:
    n = int(seconds * rate)
    head = (
        b"RIFF" + struct.pack("<I", 36 + n * 2) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
    )
    return head + b"data" + struct.pack("<I", n * 2) + b"\0\0" * n


def make(**kw):
    clock = iter(range(0, 10**6, 100))  # 100 s apart: never waits for the 1 request/s pacing
    return Voice(key="k", clock=lambda: next(clock), **kw)


def test_without_a_key_the_page_is_told_to_use_the_browser_voice():
    v = Voice(key="")
    assert not v.enabled
    with pytest.raises(VoiceError) as e:
        v.speak("hello", "en-IN", "a")
    assert e.value.status == 503


def test_speak_sends_timbre_request_with_the_key_header_and_caches():
    post = Fake()
    v = make(post=post)
    audio = v.speak("  नमस्ते   दुनिया ", "hi-IN", "a")
    assert audio.startswith(b"ID3") and len(post.calls) == 1
    url, headers, kw = post.calls[0]
    assert url.endswith("/api/v1/tts/inference") and headers == {"X-API-Key-ID": "k"}
    body = kw["json"]
    assert body["text"] == "नमस्ते दुनिया" and body["model"] == "timbre-v3.0" and body["language"] == "hi-IN"
    assert body["audio_config"]["container"] == "mp3"
    v.speak("नमस्ते दुनिया", "hi-IN", "b")  # same text: served from the cache
    assert len(post.calls) == 1


@pytest.mark.parametrize("text,lang", [("hi", "fr-FR"), ("", "en-IN"), ("x" * 2001, "en-IN")])
def test_speak_rejects_other_languages_and_bad_lengths(text, lang):
    with pytest.raises(VoiceError) as e:
        make(post=Fake()).speak(text, lang, "a")
    assert e.value.status == 400


def test_per_visitor_limit_and_daily_budget(monkeypatch):
    v = Voice(key="k", post=Fake(), clock=lambda: 5.0)
    v.last = -10  # no pacing wait
    for i in range(voice.PER_VISITOR[0]):
        v.last = -10
        v.speak(f"line {i}", "en-IN", "same")
    with pytest.raises(VoiceError) as e:
        v.speak("one more", "en-IN", "same")
    assert e.value.status == 429
    monkeypatch.setattr(voice, "DAILY_CHARS", 10)
    with pytest.raises(VoiceError) as e:
        make(post=Fake()).speak("more than ten characters", "en-IN", "other")
    assert e.value.status == 429 and "budget" in str(e.value)


def test_gnani_errors_become_502_so_the_page_falls_back():
    with pytest.raises(VoiceError) as e:
        make(post=Fake(status=500)).speak("hello", "en-IN", "a")
    assert e.value.status == 502


def test_transcribe_checks_the_wav_and_returns_the_transcript():
    post = Fake(payload={"transcript": "  Infosys  CEO arrested ", "detected_language_code": "en-IN", "success": True})
    v = make(post=post)
    with pytest.raises(VoiceError) as e:
        v.transcribe(b"not audio" * 200, "en-IN", "a")
    assert e.value.status == 400 and not post.calls
    out = v.transcribe(wav(), "indic-auto", "a")
    assert out == {"text": "Infosys CEO arrested", "language": "en-IN"}
    url, _, kw = post.calls[0]
    assert url.endswith("/stt/v3") and kw["data"] == {"language_code": "indic-auto", "model": "prisma-v3.0"}
    assert kw["files"]["audio_file"][2] == "audio/wav"
    with pytest.raises(VoiceError) as e:
        make(post=Fake(payload={"transcript": ""})).transcribe(wav(), "en-IN", "a")
    assert e.value.status == 422


def test_routes(monkeypatch):
    client = TestClient(app_module.app)
    monkeypatch.setattr(app_module, "VOICE", Voice(key=""))
    assert client.get("/api/voice").json() == {"gnani": False}
    assert client.post("/api/speak", json={"text": "hello", "lang": "en-IN"}).status_code == 503
    monkeypatch.setattr(app_module, "VOICE", make(post=Fake(payload={"transcript": "RBI hikes repo rate"})))
    assert client.get("/api/voice").json() == {"gnani": True}
    r = client.post("/api/speak", json={"text": "hello", "lang": "en-IN"})
    assert r.status_code == 200 and r.headers["content-type"] == "audio/mpeg"
    r = client.post("/api/transcribe?lang=en-IN", content=wav(), headers={"content-type": "audio/wav"})
    assert r.status_code == 200 and r.json()["text"] == "RBI hikes repo rate"
    big = client.post("/api/transcribe", content=b"\0" * (voice.MAX_AUDIO + 1), headers={"content-type": "audio/wav"})
    assert big.status_code == 413
