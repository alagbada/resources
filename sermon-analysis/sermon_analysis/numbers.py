"""Spell out numbers in English before translation.

The Yoruba voice can only speak letters, and translators tend to copy digits straight
through ("500" stays "500" and is then silently skipped). Writing numbers as English words
first makes the translator produce Yoruba number words instead, so the voice speaks them.
"""

from __future__ import annotations

import re

from .content import BOOKS, _book_pattern

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
         "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
         "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_SCALES = [(1_000_000_000, "billion"), (1_000_000, "million"), (1000, "thousand")]
_ORDINAL_EXCEPTIONS = {"one": "first", "two": "second", "three": "third", "five": "fifth",
                       "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}
_CURRENCY = {"₦": ("naira", "naira"), "$": ("dollar", "dollars"), "£": ("pound", "pounds"),
             "€": ("euro", "euros")}


def cardinal(n: int) -> str:
    """1947 → "one thousand nine hundred and forty-seven" (the form Yoruba renders best)."""
    if n < 0:
        return "minus " + cardinal(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, unit = divmod(n, 10)
        return _TENS[tens] + (f"-{_ONES[unit]}" if unit else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return f"{_ONES[hundreds]} hundred" + (f" and {cardinal(rest)}" if rest else "")
    for value, name in _SCALES:
        if n >= value:
            high, rest = divmod(n, value)
            tail = ""
            if rest:
                tail = (" and " if rest < 100 else " ") + cardinal(rest)
            return f"{cardinal(high)} {name}{tail}"
    return str(n)


def ordinal(n: int) -> str:
    words = cardinal(n)
    head, _, last = words.rpartition(" ")
    lead, dash, unit = last.rpartition("-")
    if unit in _ORDINAL_EXCEPTIONS:
        unit = _ORDINAL_EXCEPTIONS[unit]
    elif unit.endswith("y"):
        unit = unit[:-1] + "ieth"
    else:
        unit += "th"
    last = f"{lead}{dash}{unit}"
    return f"{head} {last}".strip()


def _num(s: str) -> int:
    return int(s.replace(",", ""))


_BOOK = _book_pattern()
_SCRIPTURE = re.compile(
    rf"\b(?P<book>{_BOOK})\s+(?P<ch>\d+)\s*:\s*(?P<v1>\d+)(?:\s*[-–]\s*(?P<v2>\d+))?",
    re.IGNORECASE)
_BOOK_CHAPTER = re.compile(rf"\b(?P<book>{_BOOK})\s+(?P<ch>\d+)\b(?!\s*:)", re.IGNORECASE)
_TIME = re.compile(r"\b(\d{1,2}):(\d{2})(?:\s*([ap])\.?m\b\.?)?", re.IGNORECASE)
_HOUR = re.compile(r"\b(\d{1,2})\s*([ap])\.?m\b\.?", re.IGNORECASE)
_MONEY = re.compile(r"(?P<sym>[₦$£€])\s?(?P<num>\d[\d,]*(?:\.\d+)?)(?P<scale>\s?(?:k|m|million|billion|thousand)\b)?",
                    re.IGNORECASE)
_PERCENT = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s?(%|percent\b)")
_ORDINAL = re.compile(r"\b(\d+)(st|nd|rd|th)\b", re.IGNORECASE)
_DECADE = re.compile(r"\b(1[1-9]|20)(\d)0s\b")
_DECIMAL = re.compile(r"\b(\d[\d,]*)\.(\d+)\b")
_INTEGER = re.compile(r"\b\d{1,3}(?:,\d{3})+\b|\b\d+\b")


def _decimal(whole: str, frac: str) -> str:
    return f"{cardinal(_num(whole))} point " + " ".join(_ONES[int(d)] for d in frac)


def _amount(text: str) -> str:
    return _decimal(*text.split(".")) if "." in text else cardinal(_num(text))


def spell_out_numbers(text: str) -> str:
    """Replace digits with English words, handling scripture, times, money and ordinals."""

    def scripture(m):
        out = f"{m.group('book')} chapter {cardinal(int(m.group('ch')))} verse {cardinal(int(m.group('v1')))}"
        if m.group("v2"):
            out += f" to {cardinal(int(m.group('v2')))}"
        return out

    text = _SCRIPTURE.sub(scripture, text)
    text = _BOOK_CHAPTER.sub(lambda m: f"{m.group('book')} chapter {cardinal(int(m.group('ch')))}", text)

    def time(m):
        h, mi = int(m.group(1)), int(m.group(2))
        out = cardinal(h) + ("" if mi == 0 else (f" oh {cardinal(mi)}" if mi < 10 else f" {cardinal(mi)}"))
        if m.group(3):
            out += " in the morning" if m.group(3).lower().startswith("a") else " in the evening"
        elif mi == 0:
            out += " o'clock"
        return out

    text = _TIME.sub(time, text)
    text = _HOUR.sub(lambda m: cardinal(int(m.group(1))) + (
        " in the morning" if m.group(2).lower() == "a" else " in the evening"), text)

    def money(m):
        singular, plural = _CURRENCY[m.group("sym")]
        amount = _amount(m.group("num"))
        scale = (m.group("scale") or "").strip().lower()
        scale = {"k": "thousand", "m": "million"}.get(scale, scale)
        unit = singular if amount == "one" and not scale else plural
        return " ".join(x for x in (amount, scale, unit) if x)

    text = _MONEY.sub(money, text)
    text = _PERCENT.sub(lambda m: f"{_amount(m.group(1))} percent", text)
    text = _ORDINAL.sub(lambda m: ordinal(int(m.group(1))), text)
    text = _DECADE.sub(lambda m: re.sub(r"y$", "ie", cardinal(int(m.group(1)) * 100 + int(m.group(2)) * 10)) + "s", text)
    text = _DECIMAL.sub(lambda m: _decimal(m.group(1), m.group(2)), text)
    text = _INTEGER.sub(lambda m: cardinal(_num(m.group(0))), text)
    return text


__all__ = ["cardinal", "ordinal", "spell_out_numbers", "BOOKS"]
