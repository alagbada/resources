"""Delivery measurements from word timings: speaking rate, pauses, sentences, fillers, confidence."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

PAUSE_MIN_SEC = 0.15  # gaps shorter than this are normal word joins
RUN_BREAK_SEC = 0.5  # a "speech run" ends at a pause at least this long
LOW_CONFIDENCE = 0.5
FILLERS = {"uh", "um", "er", "ah", "hmm", "mm", "erm", "eh"}
BOUNDARY_THRESHOLDS_MS = [200, 300, 400, 500, 600, 700, 800, 1000, 1200, 1500, 2000]

STOPWORDS = set(
    """a an the and or but if so of to in on at for with by from as is are was were be been
    being am i you he she it we they me him her us them my your his its our their this that
    these those there here what which who whom when where why how not no yes do does did
    done have has had will would shall should can could may might must just very all any
    some one two out up down over into about than then too also only own same such again
    let lets let's i'm you're it's that's don't can't won't i'll we're they're is it's gonna""".split()
)

_SENTENCE_END = re.compile(r"[.?!][\"')\]]*$")
_CLEAN = re.compile(r"[^\w']+")


def clean_word(word: str) -> str:
    return _CLEAN.sub("", word).lower()


def ends_sentence(word: str) -> bool:
    return bool(_SENTENCE_END.search(word.strip()))


def count_syllables(word: str) -> int:
    """Rough English syllable count; good enough for rate estimates."""
    w = clean_word(word)
    if not w:
        return 0
    if any(c.isdigit() for c in w):
        return max(1, len(w))  # "316" is spoken as several syllables
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups)
    if w.endswith("e") and not w.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(1, n)


def all_words(segments: list[dict]) -> list[dict]:
    return [w for seg in segments for w in seg["words"] if clean_word(w["word"])]


def percentiles(values, ps=(10, 50, 90, 95)) -> dict:
    if len(values) == 0:
        return {f"p{p}": None for p in ps} | {"mean": None, "max": None, "count": 0}
    arr = np.asarray(values, dtype=float)
    out = {f"p{p}": float(np.percentile(arr, p)) for p in ps}
    out.update({"mean": float(arr.mean()), "max": float(arr.max()), "count": int(arr.size)})
    return out


def gaps_with_boundaries(words: list[dict]) -> list[tuple[float, bool]]:
    """Every gap between consecutive words, flagged if the earlier word ends a sentence."""
    return [
        (max(0.0, words[i + 1]["start"] - words[i]["end"]), ends_sentence(words[i]["word"]))
        for i in range(len(words) - 1)
    ]


def boundary_table(gaps: list[tuple[float, bool]]) -> list[dict]:
    """How well "a pause of at least T ms" predicts a sentence end, for several T.

    precision: of pauses >= T, the share that really are sentence ends.
    recall:    of sentence ends, the share followed by a pause >= T.
    """
    n_bound = sum(1 for _, b in gaps if b)
    rows = []
    for t_ms in BOUNDARY_THRESHOLDS_MS:
        t = t_ms / 1000
        hits = [b for g, b in gaps if g >= t]
        tp = sum(hits)
        precision = tp / len(hits) if hits else None
        recall = tp / n_bound if n_bound else None
        f1 = None
        if precision and recall:
            f1 = 2 * precision * recall / (precision + recall)
        rows.append(
            {
                "threshold_ms": t_ms,
                "pauses_at_or_above": len(hits),
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    return rows


def best_threshold(table: list[dict]) -> dict | None:
    scored = [r for r in table if r["f1"] is not None]
    return max(scored, key=lambda r: r["f1"]) if scored else None


def split_sentences(words: list[dict]) -> list[dict]:
    sentences, current = [], []
    for w in words:
        current.append(w)
        if ends_sentence(w["word"]):
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)
    return [
        {
            "start": s[0]["start"],
            "end": s[-1]["end"],
            "words": len(s),
            "duration_sec": s[-1]["end"] - s[0]["start"],
            "text": " ".join(w["word"] for w in s),
        }
        for s in sentences
    ]


def speech_runs(words: list[dict]) -> list[dict]:
    runs, current = [], [words[0]] if words else []
    for prev, nxt in zip(words, words[1:]):
        if nxt["start"] - prev["end"] >= RUN_BREAK_SEC:
            runs.append(current)
            current = []
        current.append(nxt)
    if current:
        runs.append(current)
    return [{"words": len(r), "duration_sec": r[-1]["end"] - r[0]["start"]} for r in runs]


def rate_series(words: list[dict], duration: float, window: float, step: float) -> list[float]:
    """Words per minute in sliding windows."""
    starts = np.array([w["start"] for w in words])
    out = []
    t = 0.0
    while t + window <= max(duration, window):
        n = int(np.sum((starts >= t) & (starts < t + window)))
        out.append(n * 60 / window)
        t += step
    return out


def analyze(segments: list[dict], duration: float, speech_time: float) -> dict:
    words = all_words(segments)
    n_words = len(words)
    if n_words < 2:
        return {"word_count": n_words, "note": "Too few words were recognised to measure delivery."}

    syllables = sum(count_syllables(w["word"]) for w in words)
    per_minute = rate_series(words, duration, 60, 60)
    burst = rate_series(words, duration, 15, 5)

    gaps = gaps_with_boundaries(words)
    pauses = [g for g, _ in gaps if g >= PAUSE_MIN_SEC]
    end_gaps = [g for g, b in gaps if b]
    table = boundary_table(gaps)

    sentences = split_sentences(words)
    sentence_words = [s["words"] for s in sentences]
    sentence_secs = [s["duration_sec"] for s in sentences]
    runs = speech_runs(words)

    cleaned = [clean_word(w["word"]) for w in words]
    fillers = sum(1 for c in cleaned if c in FILLERS)
    repeats = sum(
        1 for a, b in zip(cleaned, cleaned[1:]) if a == b and a not in FILLERS and len(a) > 1
    )

    probs = [w["prob"] for w in words]
    # Common short words are often low-confidence but don't need vocabulary help.
    low_conf = Counter(
        c for c in (clean_word(w["word"]) for w in words if w["prob"] < LOW_CONFIDENCE)
        if c not in STOPWORDS and len(c) > 2
    ).most_common(40)

    pause_bins = {
        "short_150_500ms": sum(1 for p in pauses if p < 0.5),
        "medium_500_1000ms": sum(1 for p in pauses if 0.5 <= p < 1.0),
        "long_1_2s": sum(1 for p in pauses if 1.0 <= p < 2.0),
        "very_long_2s_plus": sum(1 for p in pauses if p >= 2.0),
    }

    return {
        "word_count": n_words,
        "syllable_count": syllables,
        "rate": {
            "wpm_overall": n_words / duration * 60,
            "wpm_while_speaking": n_words / speech_time * 60 if speech_time else None,
            "syllables_per_sec_while_speaking": syllables / speech_time if speech_time else None,
            "wpm_per_minute": [round(x, 1) for x in per_minute],
            "wpm_busiest_minute": max(per_minute) if per_minute else None,
            "wpm_15s_bursts": percentiles(burst, (50, 90, 95)),
        },
        "pauses": {
            "count": len(pauses),
            "per_minute": len(pauses) / duration * 60,
            "duration_sec": percentiles(pauses),
            "bins": pause_bins,
            "gap_after_sentence_end_sec": percentiles(end_gaps),
        },
        "sentence_boundaries": {
            "table": table,
            "best": best_threshold(table),
        },
        "sentences": {
            "count": len(sentences),
            "words": percentiles(sentence_words),
            "duration_sec": percentiles(sentence_secs),
            "share_over_25_words": (
                sum(1 for n in sentence_words if n > 25) / len(sentence_words)
            ),
            "longest": sorted(sentences, key=lambda s: -s["words"])[:5],
        },
        "speech_runs": {
            "words": percentiles([r["words"] for r in runs]),
            "duration_sec": percentiles([r["duration_sec"] for r in runs]),
        },
        "disfluency": {
            "fillers": fillers,
            "immediate_repeats": repeats,
            "per_100_words": (fillers + repeats) / n_words * 100,
        },
        "recognition_confidence": {
            "mean_word_prob": float(np.mean(probs)),
            "low_confidence_share": float(np.mean(np.array(probs) < LOW_CONFIDENCE)),
            "most_frequent_low_confidence_words": low_conf,
        },
        "_raw": {
            "gaps": [[round(g, 3), b] for g, b in gaps],
            "sentence_words": sentence_words,
            "sentence_secs": [round(s, 3) for s in sentence_secs],
            "speech_time_sec": speech_time,
            "duration_sec": duration,
            "word_count": n_words,
            "syllable_count": syllables,
        },
    }
