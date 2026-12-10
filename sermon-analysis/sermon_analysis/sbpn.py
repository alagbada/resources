"""Optional second recogniser: SBPN, trained on Nigerian English, Yoruba, Pidgin,
Hausa and Igbo (https://huggingface.co/ogunlao/SBPN_multilingual_base).

It is used here to
  1. map which language each stretch of the sermon is in (SBPN tags every utterance), and
  2. compare its transcript with Whisper's, overall and against a reference transcript.

Licence: CC BY-NC-SA 4.0, released "for research purposes only". Fine for this analysis;
check with the author before using it in live services.

Needs NVIDIA NeMo:  pip install "nemo_toolkit[asr]"
"""

from __future__ import annotations

import logging
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

from .audio import SAMPLE_RATE
from .content import word_error_rate
from .speech import clean_word
from .voice import write_wav

MODELS = {
    "base": "ogunlao/SBPN_multilingual_base",
    "large": "ogunlao/SBPN_multilingual_large",
}
LANGUAGE_NAMES = {"en": "English", "yo": "Yoruba", "pcm": "Nigerian Pidgin",
                  "ha": "Hausa", "ig": "Igbo"}
CHUNK_MAX_SEC = 20.0
CHUNK_MIN_SEC = 0.6
_TAG = re.compile(r"<\|?\s*([A-Za-z_-]+)\s*\|?>")


def available() -> bool:
    try:
        import nemo.collections.asr  # noqa: F401
    except Exception:
        return False
    return True


def load_model(size: str):
    logging.getLogger("nemo_logger").setLevel(logging.ERROR)
    from huggingface_hub import hf_hub_download
    from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel
    from omegaconf import open_dict

    repo = MODELS[size]
    path = hf_hub_download(repo, f"{repo.split('/')[1]}.nemo")
    # The saved config asks for a training-only loss that needs the k2 library.
    # Inference doesn't use the loss, so swap in NeMo's built-in default.
    cfg = EncDecHybridRNNTCTCBPEModel.restore_from(path, return_config=True)
    with open_dict(cfg):
        cfg.loss = {"loss_name": "default"}
    model = EncDecHybridRNNTCTCBPEModel.restore_from(path, override_config_path=cfg,
                                                      map_location="cpu")
    model.eval()
    return model


def make_chunks(speech: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge nearby speech regions into chunks of at most CHUNK_MAX_SEC, splitting long ones."""
    chunks: list[tuple[float, float]] = []
    for start, end in speech:
        if chunks and end - chunks[-1][0] <= CHUNK_MAX_SEC and start - chunks[-1][1] < 1.0:
            chunks[-1] = (chunks[-1][0], end)
            continue
        while end - start > CHUNK_MAX_SEC:
            chunks.append((start, start + CHUNK_MAX_SEC))
            start += CHUNK_MAX_SEC
        chunks.append((start, end))
    return [c for c in chunks if c[1] - c[0] >= CHUNK_MIN_SEC]


def parse_output(text: str) -> tuple[str | None, str]:
    """Split SBPN output into (language tag, text without tags)."""
    tags = _TAG.findall(text)
    lang = tags[0].lower() if tags else None
    if lang is None:
        first = text.strip().split(" ", 1)[0].lower()
        if first in LANGUAGE_NAMES:
            lang = first
            text = text.strip()[len(first):]
    return lang, " ".join(_TAG.sub(" ", text).split())


def _hyp_text(h) -> str:
    if isinstance(h, str):
        return h
    if isinstance(h, (list, tuple)):  # some NeMo versions return (best, all) or n-best lists
        return _hyp_text(h[0]) if h else ""
    return getattr(h, "text", str(h))


def transcribe_chunks(model, audio: np.ndarray, chunks: list[tuple[float, float]],
                      batch_size: int = 8) -> list[dict]:
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for i, (s, e) in enumerate(chunks):
            p = Path(tmp) / f"chunk_{i:05d}.wav"
            write_wav(p, audio[int(s * SAMPLE_RATE):int(e * SAMPLE_RATE)], SAMPLE_RATE)
            paths.append(str(p))
        for b in range(0, len(paths), 64):
            out = model.transcribe(paths[b:b + 64], batch_size=batch_size, verbose=False)
            if isinstance(out, tuple):  # hybrid models may return (best, all)
                out = out[0]
            for (s, e), hyp in zip(chunks[b:b + 64], out):
                lang, text = parse_output(_hyp_text(hyp))
                results.append({"start": s, "end": e, "language": lang, "text": text})
            print(f"    SBPN: {min(b + 64, len(paths))}/{len(paths)} chunks", file=sys.stderr)
    return results


def _whisper_text_between(segments: list[dict], start: float, end: float) -> str:
    words = [w["word"] for s in segments for w in s["words"]
             if start <= (w["start"] + w["end"]) / 2 < end]
    return " ".join(words)


def compare(sbpn: list[dict], whisper_segments: list[dict], reference: str | None) -> dict:
    sbpn_text = " ".join(c["text"] for c in sbpn)
    whisper_text = " ".join(w["word"] for s in whisper_segments for w in s["words"])

    lang_time: dict[str, float] = {}
    for c in sbpn:
        key = c["language"] or "unknown"
        lang_time[key] = lang_time.get(key, 0.0) + c["end"] - c["start"]
    total = sum(lang_time.values()) or 1.0

    # Chunks where the two recognisers disagree most: the best places to listen and judge.
    rows = []
    for c in sbpn:
        w_text = _whisper_text_between(whisper_segments, c["start"], c["end"])
        if not w_text and not c["text"]:
            continue
        n_w, n_s = len(w_text.split()), len(c["text"].split())
        if max(n_w, n_s) < 4:  # tiny fragments: timing misalignment dominates
            continue
        d = word_error_rate(w_text, c["text"]) if w_text else {"wer": 1.0}
        rows.append({"start": round(c["start"], 1), "end": round(c["end"], 1),
                     "language": c["language"], "disagreement": min(d["wer"], 1.0),
                     "differing_words": round(d["wer"] * max(n_w, 1)),
                     "whisper": w_text, "sbpn": c["text"]})
    english_rows = [r for r in rows if r["language"] in (None, "en")]

    out = {
        "chunks": len(sbpn),
        "language_share": {k: v / total for k, v in sorted(lang_time.items(), key=lambda x: -x[1])},
        "language_windows": [
            {"start": round(c["start"], 1), "end": round(c["end"], 1), "language": c["language"]}
            for c in sbpn if c["language"] not in (None, "en")
        ],
        "whisper_vs_sbpn_disagreement": word_error_rate(whisper_text, sbpn_text)["wer"],
        "most_different_chunks": sorted(english_rows, key=lambda r: -r["differing_words"])[:8],
        "sbpn_word_count": len([t for t in (clean_word(x) for x in sbpn_text.split()) if t]),
    }
    if reference:
        out["wer_vs_reference"] = {
            "whisper": word_error_rate(reference, whisper_text)["wer"],
            "sbpn": word_error_rate(reference, sbpn_text)["wer"],
        }
    return out


def as_language_windows(sbpn: list[dict]) -> list[dict]:
    """SBPN chunks in the same shape as Whisper language windows (for charts/summary)."""
    return [{"start": c["start"], "end": c["end"], "language": c["language"] or "unknown",
             "prob": 1.0 if c["language"] else 0.0} for c in sbpn]
