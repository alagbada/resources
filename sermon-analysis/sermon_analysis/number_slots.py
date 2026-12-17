"""Put reviewed Yoruba number words into translations.

Translators get numbers wrong (120 → "83", Psalm 23 → "32nd"), and the Yoruba voice can't
read digits. So before translation, every number found in the reviewed table
(translation/yoruba_numbers_review.csv) is replaced by a placeholder the translator copies
through; afterwards the placeholder is replaced by the reviewed Yoruba words.

    plan = protect("Please turn to John 3:16.", table)
    plan.render("hash")   → "Please turn to John #1#."
    fill(plan, "Ẹ yí sí Jòhánù #1#.", "hash") → "Ẹ yí sí Jòhánù orí kẹta, ẹsẹ kẹrìndínlógún."

Numbers that are not in the table (years, 250, 1947, money, times, percentages, decimals) are
spelled out in English as before and flagged for checking.

Placeholder styles (measured on 5 test sentences): AfriNLLB/NLLB keep "NUMA" best (5/5),
AfriqueGemma keeps "#1#" best (5/5). If a placeholder is lost, try the other style, then fall
back to spelled-out English.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from .numbers import _BOOK, _SCRIPTURE, spell_out_numbers

TABLE = Path(__file__).resolve().parent.parent / "translation" / "yoruba_numbers_review.csv"
NOUNS = TABLE.parent / "counted_nouns.tsv"

QUANTITY_TYPES = ("quantity", "round hundred", "round thousand", "round large")
ORDINAL_TYPE = "ordinal (chapter/verse)"

_SLOT = "\u27e6{}\u27e7"  # ⟦A⟧: internal marker, no digits, so spelling-out leaves it alone
_SLOT_RE = re.compile("\u27e6([A-Z])\u27e7")
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

_BOOK_CHAPTER = re.compile(rf"\b(?P<book>{_BOOK})\s+(?P<ch>\d+)\b(?!\s*:)", re.IGNORECASE)
_WORD_REF = re.compile(r"\b(?P<word>chapters?|verses?)\s+(?P<a>\d+)(?:\s*(?:[-–]|to)\s*(?P<b>\d+))?\b",
                       re.IGNORECASE)
_ORDINAL = re.compile(r"\b(\d+)(?:st|nd|rd|th)\b", re.IGNORECASE)
_INTEGER = re.compile(r"(?<![\d,.])(\d{1,3}(?:,\d{3})+|\d+)(?![\d,]*\d|\.\d)")
# Left for spelling out (no reviewed Yoruba form yet): times, money, percentages, decimals, decades.
_NOT_IN_TABLE = re.compile(
    r"\b\d{1,2}:\d{2}(?!\d)(?:\s*[ap]\.?m\b)?|\b\d{1,2}\s*[ap]\.?m\b|[₦$£€]\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:k|m|million|billion|thousand)\b)?"
    r"|\d[\d,]*(?:\.\d+)?\s?(?:%|percent\b)|\b\d[\d,]*\.\d+\b|\b\d{2,4}s\b",
    re.IGNORECASE)


def load_table(path: Path = TABLE) -> dict[tuple[str, int], str]:
    """{("quantity"|"ordinal", n): yoruba} from reviewed rows (corrections win)."""
    table = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            ok = r.get("correct? (y/n)", "").strip().lower()
            words = r.get("correction", "").strip() if ok == "n" else r.get("proposed_yoruba", "").strip()
            if ok not in ("y", "n") or not words:
                continue
            if r["type"] == ORDINAL_TYPE:
                table[("ordinal", int(r["number"]))] = words
            elif r["type"] in QUANTITY_TYPES:
                table[("quantity", int(r["number"]))] = words
    return table


@dataclass
class Plan:
    masked: str                       # English with ⟦A⟧ markers
    slots: list[dict] = field(default_factory=list)   # {"english", "yoruba"}
    unreviewed: list[str] = field(default_factory=list)  # numbers spelled out in English

    def tokens(self, style: str) -> list[str]:
        return [token(i, style) for i in range(len(self.slots))]

    def render(self, style: str | None) -> str:
        """English for the translator: placeholders in `style`, other numbers spelled out.
        style None → no placeholders: every number spelled out in English (the fallback)."""
        if style is None:
            text = _SLOT_RE.sub(lambda m: self.slots[_LETTERS.index(m.group(1))]["english"], self.masked)
            return spell_out_numbers(text)
        text = spell_out_numbers(self.masked)
        return _SLOT_RE.sub(lambda m: token(_LETTERS.index(m.group(1)), style), text)


def token(i: int, style: str) -> str:
    return f"#{i + 1}#" if style == "hash" else f"NUM{_LETTERS[i]}"


def style_for(kind: str) -> str:
    """Best placeholder style for a translator kind (from translation/compare.py)."""
    return "hash" if kind in ("gguf", "causal") else "num"


def other_style(style: str) -> str:
    return "num" if style == "hash" else "hash"


def _quantity(n: int, table) -> str | None:
    return table.get(("quantity", n))


def _ordinal(n: int, table) -> str | None:
    return table.get(("ordinal", n))


def _is_year(raw: str) -> bool:
    return "," not in raw and len(raw) == 4 and 1100 <= int(raw) <= 2099


def protect(text: str, table: dict) -> Plan:
    """Swap numbers that have reviewed Yoruba words for placeholders."""
    plan = Plan(text)
    out = text

    def add(english: str, yoruba: str, kind: str = "reference") -> str:
        if len(plan.slots) >= len(_LETTERS):
            return english
        plan.slots.append({"english": english, "yoruba": yoruba, "kind": kind})
        return _SLOT.format(_LETTERS[len(plan.slots) - 1])

    def verses(a: int, b: int | None) -> str | None:
        first = _ordinal(a, table)
        if b is None:
            return first
        last = _ordinal(b, table)
        return f"{first} sí {last}" if first and last else None

    # 1. Scripture references: "John 3:16" → "John ⟦A⟧" = "orí kẹta, ẹsẹ kẹrìndínlógún".
    def scripture(m):
        ch, vs = _ordinal(int(m.group("ch")), table), verses(int(m.group("v1")), m.group("v2") and int(m.group("v2")))
        if not (ch and vs):
            return m.group(0)
        ref = m.group(0)[len(m.group("book")):].strip()
        return f"{m.group('book')} " + add(ref, f"orí {ch}, ẹsẹ {vs}")

    out = _SCRIPTURE.sub(scripture, out)

    def book_chapter(m):
        ch = _ordinal(int(m.group("ch")), table)
        return f"{m.group('book')} " + add(m.group("ch"), f"orí {ch}") if ch else m.group(0)

    out = _BOOK_CHAPTER.sub(book_chapter, out)

    # 2. "chapter 5", "verses 3 to 5".
    def word_ref(m):
        a, b = int(m.group("a")), m.group("b") and int(m.group("b"))
        yo = verses(a, b)
        if not yo:
            return m.group(0)
        head = "orí" if m.group("word").lower().startswith("chapter") else "ẹsẹ"
        return add(m.group(0), f"{head} {yo}")

    out = _WORD_REF.sub(word_ref, out)

    # 3. Ordinals "3rd" → kẹta.
    out = _ORDINAL.sub(lambda m: add(m.group(0), _ordinal(int(m.group(1)), table), "ordinal")
                       if _ordinal(int(m.group(1)), table) else m.group(0), out)

    # 4. Plain counts, skipping times, money, percentages, decimals, decades and years.
    skip = [m.span() for m in _NOT_IN_TABLE.finditer(out)]

    def integer(m):
        raw = m.group(1)
        if any(a <= m.start() < b for a, b in skip):
            return raw
        n = int(raw.replace(",", ""))
        yo = None if _is_year(raw) else _quantity(n, table)
        return add(raw, yo, "quantity") if yo else raw

    out = _INTEGER.sub(integer, out)

    # Whatever digits remain will be spelled out in English: list them for checking.
    plan.unreviewed = [m.group(0).strip() for m in _NOT_IN_TABLE.finditer(out)]
    plan.unreviewed += [m.group(1) for m in _INTEGER.finditer(_NOT_IN_TABLE.sub("", out))]
    plan.masked = out
    return plan


def _plain(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text)
                   if not unicodedata.combining(c)).casefold()


def load_nouns(path: Path = NOUNS) -> set[str]:
    """Yoruba counted nouns (tone marks ignored) from counted_nouns.tsv."""
    if not path.exists():
        return set()
    out = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#") and "\t" in line:
            out.add(_plain(line.split("\t", 1)[1].strip()))
    return out


_NOUNS: set[str] | None = None


def number_after_noun(text: str, tok: str, nouns: set[str]) -> str:
    """Yoruba puts the count after the noun: "#1# ọkùnrin" → "ọkùnrin #1#"."""
    for n in (3, 2, 1):  # longest noun first ("ọmọ ìjọ" before "ọmọ")
        m = re.search(re.escape(tok) + r"\s+([^\s.,;:!?]+(?:\s+[^\s.,;:!?]+){%d})" % (n - 1), text)
        if m and _plain(m.group(1)) in nouns:
            return text[:m.start()] + m.group(1) + " " + tok + text[m.end():]
    return text


def fill(plan: Plan, yoruba: str, style: str, nouns: set[str] | None = None) -> str | None:
    """Replace placeholders with reviewed Yoruba words; None if any was lost or duplicated.
    A count the translator put before its noun is moved after it."""
    global _NOUNS
    if style is None or not plan.slots:
        return yoruba
    toks = plan.tokens(style)
    if any(yoruba.count(t) != 1 for t in toks):
        return None
    if nouns is None:
        _NOUNS = load_nouns() if _NOUNS is None else _NOUNS
        nouns = _NOUNS
    for t, slot in zip(toks, plan.slots):
        if slot.get("kind") == "quantity":
            yoruba = number_after_noun(yoruba, t, nouns)
    for t, slot in zip(toks, plan.slots):
        yoruba = yoruba.replace(t, slot["yoruba"])
    return re.sub(r"\s{2,}", " ", yoruba).strip()


__all__ = ["load_table", "protect", "fill", "Plan", "style_for", "other_style", "token", "TABLE"]
