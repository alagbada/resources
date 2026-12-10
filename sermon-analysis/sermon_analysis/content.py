"""Content measurements: scripture references, call-and-response, recurring phrases,
glossary candidates, language mixing, and accuracy against a reference transcript."""

from __future__ import annotations

import re
from collections import Counter

from .speech import STOPWORDS, clean_word

BOOKS = [
    "Genesis", "Exodus", "Leviticus", "Numbers", "Deuteronomy", "Joshua", "Judges", "Ruth",
    "1 Samuel", "2 Samuel", "1 Kings", "2 Kings", "1 Chronicles", "2 Chronicles", "Ezra",
    "Nehemiah", "Esther", "Job", "Psalms", "Psalm", "Proverbs", "Ecclesiastes",
    "Song of Solomon", "Song of Songs", "Isaiah", "Jeremiah", "Lamentations", "Ezekiel",
    "Daniel", "Hosea", "Joel", "Amos", "Obadiah", "Jonah", "Micah", "Nahum", "Habakkuk",
    "Zephaniah", "Haggai", "Zechariah", "Malachi", "Matthew", "Mark", "Luke", "John", "Acts",
    "Romans", "1 Corinthians", "2 Corinthians", "Galatians", "Ephesians", "Philippians",
    "Colossians", "1 Thessalonians", "2 Thessalonians", "1 Timothy", "2 Timothy", "Titus",
    "Philemon", "Hebrews", "James", "1 Peter", "2 Peter", "1 John", "2 John", "3 John",
    "Jude", "Revelation", "Revelations",
]

_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90,
}
_ORDINAL_PREFIX = {"first": "1", "second": "2", "third": "3", "1st": "1", "2nd": "2", "3rd": "3"}

_by_len = lambda xs: sorted(xs, key=len, reverse=True)  # noqa: E731  (longest first: "nineteen" before "nine")
_NUM_WORD = "|".join(_by_len(list(_UNITS) + list(_TENS) + ["hundred", "and"]))
_NUM_END = "|".join(_by_len(list(_UNITS) + list(_TENS)))
_NUMBER = rf"(?:\d+|(?:(?:{_NUM_WORD})[\s-]+)*(?:{_NUM_END})\b)"


def words_to_number(text: str) -> int | None:
    text = text.strip().lower()
    if text.isdigit():
        return int(text)
    total, current = 0, 0
    for tok in re.split(r"[\s-]+", text):
        if tok in _UNITS:
            current += _UNITS[tok]
        elif tok in _TENS:
            current += _TENS[tok]
        elif tok == "hundred":
            current = max(current, 1) * 100
        elif tok == "and":
            continue
        else:
            return None
    return total + current


def _book_pattern() -> str:
    names = []
    for b in sorted(BOOKS, key=len, reverse=True):
        if b[0].isdigit():
            n, rest = b.split(" ", 1)
            prefix = {"1": "(?:1|1st|first|one|I)", "2": "(?:2|2nd|second|two|II)",
                      "3": "(?:3|3rd|third|three|III)"}[n]
            names.append(rf"{prefix}\s+{re.escape(rest)}")
        else:
            names.append(re.escape(b))
    return "|".join(names)


SCRIPTURE_RE = re.compile(
    rf"\b(?P<book>{_book_pattern()})\s*,?\s+"
    rf"(?:chapter\s+)?(?P<chapter>{_NUMBER})"
    rf"(?:\s*(?::|,?\s*verses?|,?\s*vs\.?)\s*(?P<verse>{_NUMBER}))?"
    rf"(?:\s*(?:-|to|through|and)\s*(?P<verse_end>{_NUMBER}))?",
    re.IGNORECASE,
)


def _normalise_book(raw: str) -> str:
    parts = raw.split()
    if len(parts) > 1 and parts[0].lower() in {"1", "2", "3", "i", "ii", "iii", "one", "two",
                                               "three", "first", "second", "third", "1st",
                                               "2nd", "3rd"}:
        num = {"i": "1", "ii": "2", "iii": "3", "one": "1", "two": "2", "three": "3"}.get(
            parts[0].lower(), _ORDINAL_PREFIX.get(parts[0].lower(), parts[0])
        )
        return f"{num} {' '.join(p.capitalize() for p in parts[1:])}"
    name = " ".join(p.capitalize() for p in parts).replace(" Of ", " of ")
    return {"Psalm": "Psalms", "Revelations": "Revelation"}.get(name, name)


def find_scripture(segments: list[dict]) -> list[dict]:
    """Bible references with a book and at least a chapter number.

    A bare "John 3" is kept only when it says "chapter" or gives a verse, so that
    names like "Mark" or "James" in ordinary sentences are not counted.
    """
    found = []
    for seg in segments:
        for m in SCRIPTURE_RE.finditer(seg["text"]):
            chapter = words_to_number(m.group("chapter"))
            verse = words_to_number(m.group("verse")) if m.group("verse") else None
            said_chapter = "chapter" in m.group(0).lower()
            if chapter is None or chapter == 0 or (verse is None and not said_chapter):
                continue
            ref = f"{_normalise_book(m.group('book'))} {chapter}"
            if verse is not None:
                ref += f":{verse}"
                end = m.group("verse_end")
                if end and words_to_number(end) is not None:
                    ref += f"-{words_to_number(end)}"
            found.append({"time_sec": round(seg["start"], 1), "reference": ref,
                          "as_spoken": m.group(0)})
    return found


CALL_PATTERNS = {
    "say amen / somebody say": r"\b(?:somebody|everybody|can (?:i|you) (?:get|say)|say)\s+(?:an?\s+)?(?:amen|hallelujah|yes|praise)",
    "shout / clap / lift hands": r"\b(?:shout|clap|lift (?:up )?your hands|wave)\b",
    "turn to your neighbour": r"\bturn to (?:your |the )?(?:neighbou?r|person)",
    "tell / say to your neighbour": r"\b(?:tell|say to) (?:your |the )?(?:neighbou?r|person)",
    "can I get a witness": r"\bcan i get a witness",
    "are you with me / do you hear me": r"\b(?:are you (?:still )?with me|(?:do|can) you hear me|are you listening)",
}
EXCLAMATIONS = ["amen", "hallelujah", "praise the lord", "glory", "praise god", "thank you jesus"]


def find_call_response(segments: list[dict]) -> dict:
    text = " ".join(s["text"] for s in segments).lower()
    calls = {name: len(re.findall(p, text)) for name, p in CALL_PATTERNS.items()}
    exclaims = {e: len(re.findall(rf"\b{re.escape(e)}\b", text)) for e in EXCLAMATIONS}
    return {"calls": calls, "exclamations": exclaims}




def frequent_phrases(segments: list[dict], n_values=(3, 4, 5), min_count: int = 3) -> list[dict]:
    """Repeated word sequences: catchphrases that could get a fixed translation."""
    tokens = [clean_word(w["word"]) for s in segments for w in s["words"]]
    tokens = [t for t in tokens if t]
    counts: Counter = Counter()
    for n in n_values:
        for i in range(len(tokens) - n + 1):
            gram = tokens[i : i + n]
            if sum(1 for t in gram if t not in STOPWORDS) >= 2:
                counts[" ".join(gram)] += 1
    # Drop phrases fully contained in a longer phrase with the same count.
    items = [(p, c) for p, c in counts.most_common() if c >= min_count]
    kept = []
    for p, c in items:
        if not any(p in q and p != q and cq >= c for q, cq in kept):
            kept.append((p, c))
    return [{"phrase": p, "count": c} for p, c in kept[:30]]


RELIGIOUS_TERMS = [
    "god", "lord", "jesus", "christ", "holy spirit", "holy ghost", "father", "grace", "mercy",
    "salvation", "saved", "sin", "sins", "repent", "repentance", "faith", "anointing",
    "anointed", "blessing", "blessed", "covenant", "kingdom", "heaven", "hell", "devil",
    "satan", "prayer", "pray", "worship", "praise", "glory", "righteousness", "holiness",
    "redemption", "resurrection", "cross", "blood", "gospel", "scripture", "prophet",
    "prophecy", "deliverance", "miracle", "testimony", "tithe", "offering", "altar",
    "baptism", "communion", "fellowship", "church", "eternal life", "born again",
]


def glossary_candidates(segments: list[dict]) -> dict:
    """Names and terms that a translation glossary should fix in advance."""
    words = [w for s in segments for w in s["words"]]
    names: Counter = Counter()
    sentence_start = True
    for w in words:
        raw = re.sub(r"[^\w'-]", "", w["word"])
        if raw and raw[0].isupper() and not sentence_start and raw.lower() not in STOPWORDS:
            names[raw] += 1
        sentence_start = bool(re.search(r"[.?!]$", w["word"].strip()))
    text = " ".join(s["text"] for s in segments).lower()
    terms = {t: len(re.findall(rf"\b{re.escape(t)}\b", text)) for t in RELIGIOUS_TERMS}
    terms = dict(sorted(((t, c) for t, c in terms.items() if c), key=lambda x: -x[1]))
    return {
        "capitalised_names": [{"name": n, "count": c} for n, c in names.most_common(50)],
        "religious_terms": terms,
    }


def language_mixing(windows: list[dict], expected: str = "en", min_prob: float = 0.5) -> dict:
    if not windows:
        return {"measured": False}
    total = sum(w["end"] - w["start"] for w in windows)
    other = [w for w in windows if w["language"] != expected and w["prob"] >= min_prob]
    uncertain = [w for w in windows if w["prob"] < min_prob]
    other_time = sum(w["end"] - w["start"] for w in other)
    by_lang: Counter = Counter()
    for w in other:
        by_lang[w["language"]] += w["end"] - w["start"]
    return {
        "measured": True,
        "expected_language": expected,
        "windows": len(windows),
        "other_language_share": other_time / total if total else 0.0,
        "uncertain_share": sum(w["end"] - w["start"] for w in uncertain) / total if total else 0.0,
        "other_languages_sec": {k: round(v, 1) for k, v in by_lang.most_common()},
        "other_language_windows": [
            {"start": round(w["start"], 1), "end": round(w["end"], 1),
             "language": w["language"], "prob": round(w["prob"], 2)}
            for w in other
        ],
    }


_UNIT_WORDS = {v: k for k, v in _UNITS.items()}
_TEN_WORDS = {v: k for k, v in _TENS.items()}


def _under_100(n: int) -> list[str]:
    if n < 20:
        return [_UNIT_WORDS[n]]
    tens, unit = divmod(n, 10)
    return [_TEN_WORDS[tens * 10]] + ([_UNIT_WORDS[unit]] if unit else [])


def number_to_words(n: int) -> list[str]:
    """Spell a number the way it is usually spoken: years as "nineteen forty seven"."""
    if n < 100:
        return _under_100(n)
    if 1100 <= n <= 1999 or (2010 <= n <= 2099):
        hi, lo = divmod(n, 100)
        tail = ["hundred"] if lo == 0 else (["oh"] + _under_100(lo) if lo < 10 else _under_100(lo))
        return _under_100(hi) + tail
    if n < 1000:
        hi, lo = divmod(n, 100)
        return [_UNIT_WORDS[hi], "hundred"] + (_under_100(lo) if lo else [])
    if n < 1_000_000:
        hi, lo = divmod(n, 1000)
        return number_to_words(hi) + ["thousand"] + (number_to_words(lo) if lo else [])
    return [str(n)]


def normalise_for_wer(text: str) -> list[str]:
    """Lower-case words without punctuation; digits spelled out ("1950s" → nineteen fifty s)."""
    out = []
    for raw in text.replace("-", " ").split():
        tok = clean_word(raw)
        if not tok:
            continue
        m = re.fullmatch(r"(\d+)(s|st|nd|rd|th)?", tok)
        if m and int(m.group(1)) < 1_000_000:
            out += number_to_words(int(m.group(1)))
            if m.group(2) == "s":
                out.append("s")
        else:
            out.append(tok)
    return out


def word_error_rate(reference: str, hypothesis: str) -> dict:
    ref = normalise_for_wer(reference)
    hyp = normalise_for_wer(hypothesis)
    if not ref:
        return {"wer": None, "reference_words": 0}
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return {"wer": prev[-1] / len(ref), "reference_words": len(ref), "hypothesis_words": len(hyp)}
