"""Speech recognition with word timings, and spoken-language detection per stretch of speech."""

from __future__ import annotations

import sys
import time

import numpy as np
from faster_whisper import WhisperModel

from .audio import SAMPLE_RATE


def load_model(name: str, device: str, compute_type: str) -> WhisperModel:
    return WhisperModel(name, device=device, compute_type=compute_type)


def transcribe(
    model: WhisperModel,
    audio: np.ndarray,
    language: str | None,
    prompt: str | None,
    beam_size: int = 5,
) -> list[dict]:
    segments, _info = model.transcribe(
        audio,
        language=language,
        word_timestamps=True,
        vad_filter=True,
        condition_on_previous_text=False,  # avoids repetition loops on long recordings
        initial_prompt=prompt,
        beam_size=beam_size,
    )
    duration = len(audio) / SAMPLE_RATE
    out: list[dict] = []
    started = time.time()
    last_report = 0.0
    for seg in segments:
        out.append(
            {
                "start": seg.start,
                "end": seg.end,
                "text": seg.text.strip(),
                "avg_logprob": seg.avg_logprob,
                "no_speech_prob": seg.no_speech_prob,
                "words": [
                    {
                        "start": w.start,
                        "end": w.end,
                        "word": w.word.strip(),
                        "prob": w.probability,
                    }
                    for w in (seg.words or [])
                ],
            }
        )
        if time.time() - last_report > 15:
            last_report = time.time()
            pct = 100 * seg.end / duration if duration else 100
            print(
                f"    transcribed {seg.end / 60:5.1f} of {duration / 60:.1f} min "
                f"({pct:.0f}%, {time.time() - started:.0f}s elapsed)",
                file=sys.stderr,
            )
    return out


def detect_languages(
    model: WhisperModel,
    audio: np.ndarray,
    segments: list[dict],
    window_sec: float = 10.0,
) -> list[dict]:
    """Group transcript segments into ~window_sec stretches and detect each one's language."""
    windows: list[tuple[float, float]] = []
    for seg in segments:
        if windows and seg["end"] - windows[-1][0] <= window_sec:
            windows[-1] = (windows[-1][0], seg["end"])
        else:
            windows.append((seg["start"], seg["end"]))

    results = []
    for start, end in windows:
        clip = audio[int(start * SAMPLE_RATE) : int(end * SAMPLE_RATE)]
        if len(clip) < SAMPLE_RATE * 0.5:
            continue
        lang, prob, all_probs = model.detect_language(audio=clip)
        top = sorted(all_probs, key=lambda x: -x[1])[:3]
        results.append(
            {
                "start": start,
                "end": end,
                "language": lang,
                "prob": float(prob),
                "top": [(code, round(float(p), 3)) for code, p in top],
            }
        )
    return results
