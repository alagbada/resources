"""Offline end-to-end interpretation: English recording → Yoruba speech and captions.

Runs the same stages the live system will, one sentence at a time, and simulates when
a listener would hear each Yoruba sentence if the system ran live on target hardware.
"""

from __future__ import annotations

import importlib.util
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

from .audio import SAMPLE_RATE
from .speech import all_words, ends_sentence

ROOT = Path(__file__).resolve().parent.parent


def load_compare():
    """The translation comparison module (translation/compare.py) holds the model backends."""
    spec = importlib.util.spec_from_file_location("compare", ROOT / "translation" / "compare.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["compare"] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ segmentation


def sentence_end_pause(segments: list[dict], default: float = 0.8,
                       low: float = 0.3, high: float = 1.0) -> tuple[float, list[float]]:
    """The pause that marks a sentence end for this speaker, measured from the recording.

    Takes the gaps after words the recogniser ended with . ? or ! and returns just under the
    shortest typical one (× 0.95: the 10th percentile, or the shortest when there are fewer
    than 20), kept within [low, high] seconds. With fewer than two, returns `default`."""
    words = all_words(segments)
    gaps = [words[i + 1]["start"] - words[i]["end"] for i in range(len(words) - 1)
            if ends_sentence(words[i]["word"])]
    gaps = [g for g in gaps if g > 0.05]
    if len(gaps) < 2:
        return default, gaps
    return float(min(high, max(low, (np.percentile(gaps, 10) if len(gaps) >= 20 else min(gaps)) * 0.95))), gaps


def segment(segments: list[dict], max_words: int = 25,
            pause: float | None = None) -> list[list[dict]]:
    """Sentences from word timings, with long sentences split at a comma or at max_words.

    This mirrors the live segmenter: the recogniser's sentence ends, a pause of at least
    `pause` seconds (if given: catches sentence ends the recogniser didn't punctuate), and a
    forced split so listeners aren't left in silence during very long sentences.
    """
    out, current = [], []
    words = all_words(segments)
    for i, w in enumerate(words):
        current.append(w)
        gap = words[i + 1]["start"] - w["end"] if i + 1 < len(words) else 0.0
        if ends_sentence(w["word"]) or (pause is not None and gap >= pause):
            out.append(current)
            current = []
    if current:
        out.append(current)

    final = []
    for sent in out:
        while len(sent) > max_words:
            # Latest comma between 8 words in and the limit; otherwise cut at the limit.
            cut = next((i + 1 for i in range(max_words - 1, 7, -1)
                        if sent[i]["word"].rstrip().endswith((",", ";", ":"))), max_words)
            final.append(sent[:cut])
            sent = sent[cut:]
        if sent:
            final.append(sent)
    return final


def text_of(words: list[dict]) -> str:
    return " ".join(w["word"].strip() for w in words).strip()


# ------------------------------------------------------------------ Yoruba voice


class YorubaVoice:
    """Meta MMS-TTS Yoruba voice (facebook/mms-tts-yor, CC BY-NC 4.0)."""

    name = "mms-tts-yor"

    def __init__(self, seed: int = 0):
        import torch
        from transformers import AutoTokenizer, VitsModel

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained("facebook/mms-tts-yor")
        self.model = VitsModel.from_pretrained("facebook/mms-tts-yor").eval()
        self.rate = self.model.config.sampling_rate
        self.vocab = set(self.tok.get_vocab())
        self.seed = seed

    def clean(self, text: str) -> str:
        """Spell the text in the voice's own characters, keeping every tone mark and under-dot.

        The voice knows ẹ ọ ṣ as letters, á à é è í ì ó ò ú ù ń ǹ as letters, and the two tone
        marks (◌́ ◌̀) as separate characters, so "ọ̀" goes in as "ọ" + "◌̀". Anything else
        (punctuation, digits) becomes a space."""
        out = []
        for c in unicodedata.normalize("NFC", text.lower()):
            if c in self.vocab or c == " ":
                out.append(c)
                continue
            parts = unicodedata.normalize("NFD", c)
            base, marks = parts[0], parts[1:]
            if "\u0323" in marks:  # under-dot: use the dotted letter (ẹ ọ ṣ)
                base = unicodedata.normalize("NFC", base + "\u0323")
                marks = marks.replace("\u0323", "")
            if base not in self.vocab:
                out.append(" ")
                continue
            joined = unicodedata.normalize("NFC", base + marks)
            out.append(joined if joined in self.vocab else
                       base + "".join(m for m in marks if m in self.vocab))
        return " ".join("".join(out).split())

    def speak(self, text: str) -> np.ndarray:
        clean = self.clean(text)
        if not clean:
            return np.zeros(0, dtype=np.float32)
        self.torch.manual_seed(self.seed)  # same text → same audio
        ids = self.tok(clean, return_tensors="pt")
        with self.torch.inference_mode():
            wav = self.model(**ids).waveform[0].numpy().astype(np.float32)
        peak = np.abs(wav).max() or 1.0
        return wav * (0.8 / peak)


# ------------------------------------------------------------------ live timing simulation


DEFAULT_LATENCY = {  # seconds, for target hardware (a GPU PC); override on the command line
    "end_of_sentence_wait": 0.8,
    "recognition": 0.5,
    "translation": 1.0,
    "voice": 0.7,
}


def simulate_live(sentences: list[dict], latency: dict, gap: float = 0.25) -> None:
    """When would each Yoruba sentence start playing if the system ran live?

    A sentence is ready once the preacher finishes it plus processing time. If the
    previous Yoruba sentence is still playing, it waits its turn (a backlog).
    """
    processing = sum(latency.values())
    free_at = 0.0
    for s in sentences:
        ready = s["en_end"] + processing
        start = max(ready, free_at + gap if free_at else ready)
        s["play_start"] = start
        s["play_end"] = start + s["yo_duration"]
        s["lag_after_sentence_end"] = start - s["en_end"]
        s["waited_for_previous"] = max(0.0, start - ready)
        free_at = s["play_end"]


def place(track: np.ndarray, clip: np.ndarray, start_sec: float, rate: int) -> np.ndarray:
    i = int(start_sec * rate)
    end = i + len(clip)
    if end > len(track):
        track = np.concatenate([track, np.zeros(end - len(track), dtype=np.float32)])
    track[i:end] += clip
    return track


def resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst or len(x) == 0:
        return x
    n = int(len(x) * dst / src)
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(path: Path, items: list[tuple[float, float, str]]) -> None:
    lines = []
    for n, (a, b, text) in enumerate(items, 1):
        lines += [str(n), f"{srt_time(a)} --> {srt_time(b)}", text, ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def tone_mark_issues(yoruba: str) -> list[str]:
    """Words that look Yoruba but carry no tone marks at all (likely mistakes)."""
    compare = sys.modules.get("compare")
    words = compare.words(yoruba) if compare else re.findall(r"\w+", yoruba)
    vowels = set("aeiou")
    out = []
    for w in words:
        plain = "".join(c for c in unicodedata.normalize("NFD", w) if not unicodedata.combining(c))
        many_vowels = sum(c in vowels for c in plain.lower()) >= 3
        if many_vowels and not compare.has_marks(w) and w[0].islower():
            out.append(w)
    return out


def timed(fn, *a):
    t = time.time()
    r = fn(*a)
    return r, time.time() - t


def speech_rate_note(ratio: float | None) -> str:
    if ratio is None:
        return ""
    if ratio > 1.15:
        return ("Yoruba speech is longer than the English, so a live system will fall "
                "behind during fast stretches unless the voice speaks faster or the "
                "translation is more concise.")
    if ratio < 0.9:
        return "Yoruba speech is shorter than the English, so the system can keep up."
    return "Yoruba and English take about the same time, so the system can keep pace."
