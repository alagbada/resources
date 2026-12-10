"""Audio-level measurements: file format, loudness, clipping, noise and music in pauses."""

from __future__ import annotations

import av
import numpy as np
from faster_whisper.vad import VadOptions, get_speech_timestamps

SAMPLE_RATE = 16000
FRAME_SEC = 0.05  # 50 ms analysis frames
SILENCE_DB = -60.0


def probe(path: str) -> dict:
    """Return the original file's format details (before resampling)."""
    with av.open(path) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError(f"No audio stream in {path}")
        ctx = stream.codec_context
        duration = None
        if container.duration:
            duration = container.duration / 1_000_000
        return {
            "codec": ctx.name,
            "sample_rate": ctx.sample_rate,
            "channels": ctx.channels,
            "bit_rate": stream.bit_rate or container.bit_rate,
            "duration_sec": duration,
        }


def load(path: str, rate: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any format ffmpeg understands into mono float32 (16 kHz by default).

    Decodes with PyAV directly: faster-whisper's own helper passes options that
    newer PyAV releases reject.
    """
    resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)
    chunks = []
    with av.open(path) as container:
        stream = next(s for s in container.streams if s.type == "audio")
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):  # flush
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        raise ValueError(f"No audio decoded from {path}")
    return (np.concatenate(chunks).astype(np.float32) / 32768.0)


def detect_speech(audio: np.ndarray) -> list[tuple[float, float]]:
    """Speech regions (seconds) from the Silero voice-activity detector."""
    opts = VadOptions(min_silence_duration_ms=300, speech_pad_ms=100)
    stamps = get_speech_timestamps(audio, opts, sampling_rate=SAMPLE_RATE)
    return [(s["start"] / SAMPLE_RATE, s["end"] / SAMPLE_RATE) for s in stamps]


def _frames(audio: np.ndarray) -> np.ndarray:
    n = int(SAMPLE_RATE * FRAME_SEC)
    usable = len(audio) // n * n
    return audio[:usable].reshape(-1, n)


def _to_db(x: np.ndarray) -> np.ndarray:
    return 20 * np.log10(np.maximum(x, 1e-10))


def _speech_mask(n_frames: int, speech: list[tuple[float, float]]) -> np.ndarray:
    centers = (np.arange(n_frames) + 0.5) * FRAME_SEC
    mask = np.zeros(n_frames, dtype=bool)
    for start, end in speech:
        mask |= (centers >= start) & (centers < end)
    return mask


def _quiet_mask(n_frames: int, speech: list[tuple[float, float]], duration: float,
                min_gap: float = 1.0, edge: float = 0.3) -> np.ndarray:
    """Frames inside real gaps between speech: at least min_gap long, with `edge`
    seconds trimmed from each side so the room's echo of the voice isn't counted."""
    gaps, prev_end = [], 0.0
    for start, end in speech:
        gaps.append((prev_end, start))
        prev_end = end
    gaps.append((prev_end, duration))
    centers = (np.arange(n_frames) + 0.5) * FRAME_SEC
    mask = np.zeros(n_frames, dtype=bool)
    for start, end in gaps:
        if end - start >= min_gap:
            mask |= (centers >= start + edge) & (centers < end - edge)
    return mask


def _spectral_flatness(frames: np.ndarray) -> np.ndarray:
    """Near 0 = tonal (music, hum); near 1 = noise-like."""
    window = np.hanning(frames.shape[1])
    power = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2 + 1e-12
    return np.exp(np.mean(np.log(power), axis=1)) / np.mean(power, axis=1)


def analyze(audio: np.ndarray, speech: list[tuple[float, float]]) -> dict:
    frames = _frames(audio)
    if len(frames) == 0:
        raise ValueError("Audio is too short to analyse")

    frame_db = _to_db(np.sqrt(np.mean(frames**2, axis=1)))
    speech_mask = _speech_mask(len(frames), speech)
    pause_mask = _quiet_mask(len(frames), speech, len(audio) / SAMPLE_RATE)
    # Ignore digital silence (e.g. padding at the start/end of a file).
    pause_mask &= frame_db > -90
    pause_mask &= ~speech_mask

    peak = float(np.max(np.abs(audio)))
    clip_fraction = float(np.mean(np.abs(audio) >= 0.999))

    speech_db = frame_db[speech_mask]
    pause_db = frame_db[pause_mask]

    speech_level = float(np.median(speech_db)) if speech_db.size else None
    background_level = float(np.median(pause_db)) if pause_db.size >= 20 else None
    snr = None
    if speech_level is not None and background_level is not None:
        snr = speech_level - background_level

    # Shouting / loud bursts: speech frames 10 dB+ above the typical speech level.
    loud_fraction = None
    loudness_range = None
    if speech_db.size:
        loud_fraction = float(np.mean(speech_db > speech_level + 10))
        loudness_range = float(np.percentile(speech_db, 95) - np.percentile(speech_db, 10))

    # Music / sustained tones during pauses: audible AND tonal.
    music_in_pauses = None
    if pause_mask.sum() >= 20:  # at least 1 s of real gaps to judge from
        flat = _spectral_flatness(frames[pause_mask])
        audible = pause_db > -50
        music_in_pauses = float(np.mean(audible & (flat < 0.05)))

    # One loudness value per second, for the chart.
    per_sec = int(1 / FRAME_SEC)
    n_sec = len(frame_db) // per_sec
    loudness_per_sec = (
        np.median(frame_db[: n_sec * per_sec].reshape(n_sec, per_sec), axis=1).round(1).tolist()
    )

    duration = len(audio) / SAMPLE_RATE
    speech_time = float(sum(e - s for s, e in speech))

    return {
        "duration_sec": duration,
        "speech_time_sec": speech_time,
        "speech_ratio": speech_time / duration if duration else 0.0,
        "quiet_gap_time_sec": float(pause_mask.sum() * FRAME_SEC),
        "overall_rms_dbfs": float(_to_db(np.sqrt(np.mean(audio**2)))),
        "peak_dbfs": float(_to_db(peak)),
        "clipping_fraction": clip_fraction,
        "speech_level_dbfs": speech_level,
        "background_level_dbfs": background_level,
        "snr_db": snr,
        "speech_loudness_range_db": loudness_range,
        "loud_burst_fraction": loud_fraction,
        "music_or_tone_in_pauses_fraction": music_in_pauses,
        "loudness_per_sec_dbfs": loudness_per_sec,
    }
