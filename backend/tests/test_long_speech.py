"""Long text is spoken a sentence-sized chunk at a time, and a GPU crash restarts the worker."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "app" / "engines"))
import speech_base  # noqa: E402
import speech_worker  # noqa: E402
from speech_base import PARAGRAPH_PAUSE, SENTENCE_PAUSE, split_for_speech  # noqa: E402

from tests.test_delegation import AUTH, chat, client, install, tool_call  # noqa: E402, F401


def test_short_text_is_one_chunk():
    assert split_for_speech("Hello there. How are you?") == [
        ("Hello there. How are you?", PARAGRAPH_PAUSE)
    ]


def test_long_text_splits_at_sentences_and_keeps_every_word():
    sentence = "The quick brown fox jumps over the lazy dog again and again."
    text = " ".join([sentence] * 40)
    chunks = split_for_speech(text, 300)
    assert len(chunks) > 5
    assert all(len(c) <= 300 for c, _ in chunks)
    assert all(c.endswith(".") for c, _ in chunks)
    assert " ".join(c for c, _ in chunks) == text
    assert [p for _, p in chunks[:-1]] == [SENTENCE_PAUSE] * (len(chunks) - 1)


def test_paragraphs_never_share_a_chunk_and_pause_longer():
    chunks = split_for_speech("First paragraph.\n\nSecond one! “Quoted.” Done?")
    assert chunks == [
        ("First paragraph.", PARAGRAPH_PAUSE),
        ("Second one! “Quoted.” Done?", PARAGRAPH_PAUSE),
    ]


def test_a_sentence_too_long_breaks_at_commas_then_words():
    clauses = ", ".join(["one clause of several words"] * 20) + "."
    chunks = split_for_speech(clauses, 100)
    assert all(len(c) <= 100 for c, _ in chunks)
    assert " ".join(c for c, _ in chunks) == clauses
    words = "word " * 120
    chunks = split_for_speech(words, 50)
    assert all(len(c) <= 50 for c, _ in chunks)
    assert " ".join(c for c, _ in chunks).split() == words.split()


def test_chunks_without_words_are_dropped():
    assert split_for_speech("---\n\n***\n\n...") == []
    assert [c for c, _ in split_for_speech("Hi.\n\n---\n\nBye.")] == ["Hi.", "Bye."]


class Fake(speech_base.Backend):
    max_chars = 40

    def __init__(self):
        self.heard: list[str] = []

    def speak(self, text, voice, speed, profile=None):
        self.heard.append(text)
        return np.ones(len(text), np.float32), 100


def test_the_worker_speaks_each_chunk_and_joins_them_with_pauses():
    backend = Fake()
    text = "One two three four five. Six seven eight nine ten.\n\nEleven twelve."
    samples, rate = speech_worker.say(backend, {"text": text})
    assert rate == 100
    assert backend.heard == [
        "One two three four five.",
        "Six seven eight nine ten.",
        "Eleven twelve.",
    ]
    spoken = sum(len(t) for t in backend.heard)
    pauses = int(100 * SENTENCE_PAUSE) + int(100 * PARAGRAPH_PAUSE)
    assert len(samples) == spoken + pauses
    assert samples[-1] == 1.0


def test_nothing_to_say_is_an_error():
    with pytest.raises(ValueError, match="no words"):
        speech_worker.say(Fake(), {"text": "  ---  "})


class Crashing(speech_base.Backend):
    def __init__(self):
        pass

    def speak(self, text, voice, speed, profile=None):
        raise RuntimeError("CUDA error: device-side assert triggered")


def test_a_gpu_crash_restarts_the_worker(monkeypatch):
    restarts = []
    monkeypatch.setattr(speech_worker, "_exit_soon", lambda: restarts.append(1))
    monkeypatch.setattr(speech_worker, "_model", lambda body: Crashing())
    with pytest.raises(RuntimeError):
        speech_worker.speak({"text": "Hello."})
    assert restarts == [1]


def test_other_errors_keep_the_worker(monkeypatch):
    restarts = []
    monkeypatch.setattr(speech_worker, "_exit_soon", lambda: restarts.append(1))
    monkeypatch.setattr(speech_worker, "_model", lambda body: Fake())
    with pytest.raises(ValueError):
        speech_worker.speak({"text": "..."})
    assert restarts == []


def test_amy_makes_a_described_voice_and_knows_the_users_voices(client):  # noqa: F811
    install(client.app, "audio", "kokoro-82m")
    events, seen = chat(
        client,
        [
            tool_call("create_voice", {"name": "Grandpa", "description": "A warm older man"}),
            [{"content": "Done."}],
        ],
    )
    result = next(e for e in events if e["type"] == "tool_result")["output"]
    assert "Grandpa" in result and "custom:" in result
    voices = client.get("/api/voices", headers=AUTH).json()
    assert voices[0]["name"] == "Grandpa" and voices[0]["kind"] == "design"
    _, seen = chat(client, [[{"content": "ok"}]])
    speak = next(t for t in seen[0]["tools"] if t["function"]["name"] == "speak")
    hint = speak["function"]["parameters"]["properties"]["voice"]["description"]
    assert "Grandpa (custom:" in hint
