"""Voice profile: pitch statistics and clean reference clips of the preacher's voice.

The live pipeline should speak Yoruba in the preacher's own voice. Voice cloning and
voice conversion models need short, clean samples of that voice, and pitch statistics
help check that the converted voice sounds like the same person.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from .audio import SAMPLE_RATE

FRAME = 640  # 40 ms at 16 kHz
HOP = 320  # 20 ms
FMIN, FMAX = 60.0, 400.0
VOICED_THRESHOLD = 0.5
MAX_FRAMES = 30000  # subsample long recordings for speed


def _pitch_frames(audio: np.ndarray) -> np.ndarray:
    """F0 in Hz per frame (NaN where unvoiced), via normalised autocorrelation."""
    n = (len(audio) - FRAME) // HOP + 1
    if n <= 0:
        return np.array([])
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    frames = audio[idx]
    frames = frames - frames.mean(axis=1, keepdims=True)
    energy = np.sum(frames**2, axis=1)
    spec = np.fft.rfft(frames, n=2 * FRAME, axis=1)
    ac = np.fft.irfft(np.abs(spec) ** 2, axis=1)[:, :FRAME]
    ac = ac / np.maximum(energy[:, None], 1e-10)

    lo, hi = int(SAMPLE_RATE / FMAX), int(SAMPLE_RATE / FMIN)
    region = ac[:, lo:hi]
    lag = np.argmax(region, axis=1)
    peak = region[np.arange(n), lag]
    lag = lag + lo

    # Parabolic interpolation around the peak for sub-sample accuracy.
    left = ac[np.arange(n), np.clip(lag - 1, 0, FRAME - 1)]
    right = ac[np.arange(n), np.clip(lag + 1, 0, FRAME - 1)]
    denom = left - 2 * peak + right
    shift = np.where(np.abs(denom) > 1e-10, 0.5 * (left - right) / denom, 0.0)
    f0 = SAMPLE_RATE / (lag + np.clip(shift, -1, 1))

    loud = 10 * np.log10(np.maximum(energy / FRAME, 1e-12)) > -50
    return np.where((peak > VOICED_THRESHOLD) & loud, f0, np.nan)


def _semitones(hi: float, lo: float) -> float:
    return float(12 * np.log2(hi / lo))


def pitch_profile(audio: np.ndarray, speech: list[tuple[float, float]]) -> dict:
    parts = [audio[int(s * SAMPLE_RATE) : int(e * SAMPLE_RATE)] for s, e in speech]
    parts = [p for p in parts if len(p) > FRAME]
    if not parts:
        return {"measured": False}
    f0 = np.concatenate([_pitch_frames(p) for p in parts])
    if len(f0) > MAX_FRAMES:
        f0 = f0[:: len(f0) // MAX_FRAMES]
    voiced = f0[~np.isnan(f0)]
    if voiced.size < 50:
        return {"measured": False}
    # Drop octave errors: values far from the median.
    med = np.median(voiced)
    voiced = voiced[(voiced > med / 1.9) & (voiced < med * 1.9)]
    p5, p10, p50, p90, p95 = np.percentile(voiced, [5, 10, 50, 90, 95])
    return {
        "measured": True,
        "median_hz": float(p50),
        "p10_hz": float(p10),
        "p90_hz": float(p90),
        "range_semitones_p5_p95": _semitones(p95, p5),
        "voiced_share_of_speech": float((~np.isnan(f0)).mean()),
    }


def pick_reference_clips(
    segments: list[dict],
    audio_db_per_sec: list[float],
    count: int = 5,
    min_sec: float = 6.0,
    max_sec: float = 15.0,
) -> list[dict]:
    """Choose clean, confidently recognised stretches of the preacher's voice.

    Prefers segments with high word confidence and a steady level (no shouting peaks
    or drop-outs), spread across the sermon.
    """
    candidates = []
    for seg in segments:
        dur = seg["end"] - seg["start"]
        words = seg["words"]
        if not (min_sec <= dur <= max_sec) or len(words) < 8:
            continue
        mean_prob = float(np.mean([w["prob"] for w in words]))
        secs = audio_db_per_sec[int(seg["start"]) : int(seg["end"]) + 1]
        steadiness = float(np.std(secs)) if secs else 99.0
        if mean_prob < 0.8 or seg.get("no_speech_prob", 0) > 0.3:
            continue
        candidates.append({
            "start": seg["start"], "end": seg["end"], "duration_sec": dur,
            "mean_word_prob": mean_prob, "level_std_db": steadiness,
            "text": seg["text"], "score": mean_prob - 0.02 * steadiness,
        })
    candidates.sort(key=lambda c: -c["score"])

    chosen: list[dict] = []
    for c in candidates:  # keep clips at least 60 s apart for variety
        if all(abs(c["start"] - x["start"]) > 60 for x in chosen):
            chosen.append(c)
        if len(chosen) == count:
            break
    return sorted(chosen, key=lambda c: c["start"])


def clean_speech_minutes(segments: list[dict]) -> float:
    """Minutes of confidently recognised speech: a rough measure of usable voice data."""
    total = 0.0
    for seg in segments:
        words = seg["words"]
        if words and np.mean([w["prob"] for w in words]) >= 0.8:
            total += seg["end"] - seg["start"]
    return total / 60


def write_wav(path: Path, samples: np.ndarray, rate: int) -> None:
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(rate)
        fh.writeframes(pcm.tobytes())


def pick_clips_from_speech(
    speech: list[tuple[float, float]],
    audio_db_per_sec: list[float],
    count: int = 5,
    min_sec: float = 6.0,
    max_sec: float = 15.0,
    max_gap: float = 0.5,
) -> list[dict]:
    """Language-independent clip choice, from detected speech and audio level alone.

    Used for Yoruba recordings (e.g. a translator's voice), where English word
    confidence can't vouch for clip quality.
    """
    # Join speech regions separated by short gaps into phrases of up to max_sec.
    phrases: list[list[float]] = []
    for start, end in speech:
        if phrases and start - phrases[-1][1] <= max_gap and end - phrases[-1][0] <= max_sec:
            phrases[-1][1] = end
        else:
            phrases.append([start, end])

    candidates = []
    for start, end in phrases:
        dur = end - start
        if not (min_sec <= dur <= max_sec):
            continue
        secs = audio_db_per_sec[int(start): int(end) + 1]
        if not secs or min(secs) < -60:
            continue
        steadiness = float(np.std(secs))
        candidates.append({"start": start, "end": end, "duration_sec": dur,
                           "mean_word_prob": None, "level_std_db": steadiness,
                           "text": "", "score": -steadiness})
    candidates.sort(key=lambda c: -c["score"])
    chosen: list[dict] = []
    for c in candidates:
        if all(abs(c["start"] - x["start"]) > 60 for x in chosen):
            chosen.append(c)
        if len(chosen) == count:
            break
    return sorted(chosen, key=lambda c: c["start"])
