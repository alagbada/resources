"""Live English → Yoruba interpretation engine.

Audio arrives in small chunks (16 kHz mono float32). The Endpointer cuts it into sentences
at the speaker's pause (or after max_seconds of unbroken speech); a single worker thread then
recognises, translates and speaks each sentence, in order, and reports events:

    {"type": "heard",   "id", "start", "end"}                     sentence cut, being processed
    {"type": "english", "id", "text", "asr_seconds"}
    {"type": "yoruba",  "id", "text", "wav" (bytes), "delay", ...} ready to play
    {"type": "skipped", "id", "reason"}                            noise / nothing recognised
"""

from __future__ import annotations

import queue
import threading
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SR = 16000


# ------------------------------------------------------------------ sentence ends from pauses


@dataclass
class Endpointer:
    """Cuts a live audio stream into utterances at pauses of at least `pause` seconds."""

    pause: float = 0.5
    max_seconds: float = 15.0
    check_every: float = 0.2
    pad: float = 0.15
    buf: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    offset: int = 0          # stream position (samples) of buf[0]
    _since_check: int = 0

    vad: object = None       # fn(audio, opts) -> [{"start", "end"}] in samples; Silero by default

    def __post_init__(self):
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        self._vad = self.vad or get_speech_timestamps
        # Short min-silence so every gap is visible; we apply our own pause rule.
        self._opts = VadOptions(min_silence_duration_ms=100, speech_pad_ms=0,
                                min_speech_duration_ms=150)

    def feed(self, chunk: np.ndarray) -> list[tuple[float, float, np.ndarray]]:
        """Add audio; return finished utterances as (start_s, end_s, audio)."""
        self.buf = np.concatenate([self.buf, chunk.astype(np.float32)])
        self._since_check += len(chunk)
        if self._since_check < self.check_every * SR:
            return []
        self._since_check = 0
        return self._cut(final=False)

    def flush(self) -> list[tuple[float, float, np.ndarray]]:
        return self._cut(final=True)

    def _cut(self, final: bool) -> list[tuple[float, float, np.ndarray]]:
        out = []
        while True:
            speech = self._vad(self.buf, self._opts) if len(self.buf) else []
            if not speech:
                keep = int(0.5 * SR)  # drop silence, keep a little lead-in
                if len(self.buf) > keep:
                    self.offset += len(self.buf) - keep
                    self.buf = self.buf[-keep:]
                return out
            gap_need = int(self.pause * SR)
            cut = None
            for a, b in zip(speech, speech[1:]):           # a pause inside the buffer
                if b["start"] - a["end"] >= gap_need:
                    cut = a["end"]
                    break
            if cut is None and len(self.buf) - speech[-1]["end"] >= gap_need:
                cut = speech[-1]["end"]                     # trailing pause
            if cut is None and (speech[-1]["end"] - speech[0]["start"]) > self.max_seconds * SR:
                # Long unbroken speech: cut at the widest gap, else at the limit.
                gaps = [(b["start"] - a["end"], a["end"]) for a, b in zip(speech, speech[1:])]
                cut = max(gaps)[1] if gaps else speech[0]["start"] + int(self.max_seconds * SR)
            if cut is None and final:
                cut = speech[-1]["end"]
            if cut is None:
                return out
            pad = int(self.pad * SR)
            start = max(0, speech[0]["start"] - pad)
            end = min(len(self.buf), cut + pad)
            out.append(((self.offset + speech[0]["start"]) / SR, (self.offset + cut) / SR,
                        self.buf[start:end].copy()))
            self.offset += end
            self.buf = self.buf[end:]
            if final and not len(self.buf):
                return out


# ------------------------------------------------------------------ the engine


_NOISE = {"", "you", "thank you.", "thanks for watching!", "thank you for watching.", "bye."}


def wav_bytes(samples: np.ndarray, rate: int) -> bytes:
    import io

    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    bio = io.BytesIO()
    with wave.open(bio, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return bio.getvalue()


class LiveInterpreter:
    """Holds the models; one session at a time feeds audio and receives events."""

    def __init__(self, translator: str, asr_model: str = "small", device: str = "auto",
                 prompt: str | None = None, log=print):
        import torch
        from faster_whisper import WhisperModel

        from . import pipeline
        from .translate import YorubaTranslator

        self.device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(__import__("os").cpu_count() or 4)
        log(f"loading speech recognition (Whisper {asr_model}, {self.device})…")
        self.asr = WhisperModel(asr_model, device=self.device,
                                compute_type="int8" if self.device == "cpu" else "float16")
        log(f"loading translator ({translator})…")
        self.translator = YorubaTranslator(translator, self.device)
        log("loading Yoruba voice…")
        self.voice = pipeline.YorubaVoice()
        self.prompt = prompt
        self.names = {"asr": f"whisper-{asr_model}", "translator": translator,
                      "voice": self.voice.name, "device": self.device}
        self.log = log
        self.warm_up()

    def warm_up(self):
        """Run each model once so the first real sentence isn't slow."""
        t = time.time()
        list(self.asr.transcribe(np.zeros(SR, dtype=np.float32), language="en")[0])
        self.translator.translate("Praise the Lord.")
        self.voice.speak("Ẹ yin Olúwa.")
        self.log(f"ready (warm-up {time.time() - t:.1f} s)")

    def recognise(self, audio: np.ndarray) -> tuple[str, float]:
        # Only the user's own hint (names, terms) as a prompt: feeding the previous sentence
        # made the recogniser repeat its wording ("I'm going to…" → "We are going to…").
        segs, _ = self.asr.transcribe(audio, language="en", beam_size=5, vad_filter=False,
                                      condition_on_previous_text=False, initial_prompt=self.prompt)
        segs = list(segs)
        text = " ".join(s.text.strip() for s in segs).strip()
        no_speech = max((s.no_speech_prob for s in segs), default=1.0)
        return text, no_speech

    def speak(self, yoruba: str) -> tuple[bytes, float]:
        from . import pipeline

        clip = self.voice.speak(yoruba)
        return wav_bytes(clip, self.voice.rate), len(clip) / self.voice.rate


class Session:
    """One recording session: audio in, events out, everything saved."""

    def __init__(self, engine: LiveInterpreter, emit, pause: float = 0.5,
                 max_seconds: float = 15.0, save_dir: Path | None = None):
        self.engine, self.emit = engine, emit
        self.endpointer = Endpointer(pause=pause, max_seconds=max_seconds)
        self.jobs: queue.Queue = queue.Queue()
        self.n = 0
        self.received = 0                   # samples received
        self.t0 = None                      # wall time of the first sample
        self.records: list[dict] = []
        self.save_dir = save_dir
        self._wav = None
        if save_dir:
            save_dir.mkdir(parents=True, exist_ok=True)
            self.name = time.strftime("live_%Y%m%d_%H%M%S")
            self._wav = wave.open(str(save_dir / f"{self.name}.wav"), "wb")
            self._wav.setnchannels(1)
            self._wav.setsampwidth(2)
            self._wav.setframerate(SR)
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()

    # Audio in (called from the server for each chunk).
    def feed(self, chunk: np.ndarray):
        if self.t0 is None:
            self.t0 = time.time()
        self.received += len(chunk)
        if self._wav:
            self._wav.writeframes((np.clip(chunk, -1, 1) * 32767).astype("<i2").tobytes())
        for start, end, audio in self.endpointer.feed(chunk):
            self._queue(start, end, audio)

    def _queue(self, start, end, audio):
        self.n += 1
        # Wall-clock time the speaker stopped: when sample `end` arrived.
        stopped_at = self.t0 + end if self.t0 else time.time()
        self.emit({"type": "heard", "id": self.n, "start": round(start, 2), "end": round(end, 2)})
        self.jobs.put((self.n, start, end, audio, stopped_at))

    def stop(self):
        for start, end, audio in self.endpointer.flush():
            self._queue(start, end, audio)
        self.jobs.put(None)
        self.worker.join()
        if self._wav:
            self._wav.close()
        return self.summary()

    def _work(self):
        while (job := self.jobs.get()) is not None:
            try:
                self._process(*job)
            except Exception as exc:  # keep the session alive
                self.engine.log(f"sentence {job[0]} failed: {exc!r}")
                self.emit({"type": "skipped", "id": job[0], "reason": f"error: {exc}"})

    def _process(self, n, start, end, audio, stopped_at):
        e = self.engine
        t = time.time()
        english, no_speech = e.recognise(audio)
        asr_s = time.time() - t
        if english.lower() in _NOISE or no_speech > 0.8:
            self.emit({"type": "skipped", "id": n, "reason": "no speech recognised"})
            return
        self.emit({"type": "english", "id": n, "text": english, "asr_seconds": round(asr_s, 2)})
        t = time.time()
        result = e.translator.translate(english)
        mt_s = time.time() - t
        t = time.time()
        wav, dur = e.speak(result["yoruba"])
        tts_s = time.time() - t
        delay = time.time() - stopped_at
        rec = {"id": n, "start": round(start, 2), "end": round(end, 2), "english": english,
               **{k: v for k, v in result.items()},
               "asr_seconds": round(asr_s, 2), "translate_seconds": round(mt_s, 2),
               "voice_seconds": round(tts_s, 2), "yoruba_duration": round(dur, 2),
               "english_duration": round(end - start, 2),
               "delay_after_speaker_stopped": round(delay, 2)}
        self.records.append(rec)
        self.emit({"type": "yoruba", **rec, "wav": wav})

    def summary(self) -> dict:
        r = self.records
        out = {"sentences": len(r), "audio_seconds": round(self.received / SR, 1),
               "pause": self.endpointer.pause, **self.engine.names}
        if r:
            d = [x["delay_after_speaker_stopped"] for x in r]
            out.update({
                "delay_median": round(float(np.median(d)), 2), "delay_max": round(max(d), 2),
                "asr_median": round(float(np.median([x["asr_seconds"] for x in r])), 2),
                "translate_median": round(float(np.median([x["translate_seconds"] for x in r])), 2),
                "voice_median": round(float(np.median([x["voice_seconds"] for x in r])), 2),
            })
        if self.save_dir:
            import json

            (self.save_dir / f"{self.name}.json").write_text(json.dumps(
                {"summary": out, "sentences": r}, ensure_ascii=False, indent=1), encoding="utf-8")
            out["saved"] = str(self.save_dir / f"{self.name}.wav")
        return out
