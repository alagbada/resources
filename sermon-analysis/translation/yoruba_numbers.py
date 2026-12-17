#!/usr/bin/env python3
"""Generate Yoruba number words for native-speaker review.

    python translation/yoruba_numbers.py            # writes yoruba_numbers_review.csv

The translators often get large Yoruba numbers wrong (e.g. 120 → "83"), so the live
pipeline should insert numbers itself from a reviewed table. This script drafts that
table using the traditional counting rules:

  * base words every ten: ogún (20), ọgbọ̀n (30), ogójì (40), àádọ́ta (50) … igba (200)
  * 1–4 above a base:  unit + "lé" + base       mọ́kànlélógún   = 1 + 20      = 21
  * 5 below a base:    márùn + "dín" + base     márùndínlógójì  = 40 − 5      = 35
                       (15 and 25 have their own words: mẹ́ẹ̀ẹ́dógún, mẹ́ẹ̀ẹ́dọ́gbọ̀n)
  * 1–4 below a base:  unit + "dín" + base      mẹ́rìndínlógún  = 20 − 4      = 16
  * ordinals swap the leading "m" for "k":      kẹrìndínlógún   = 16th

EVERY ROW IS A DRAFT. A fluent Yoruba speaker must check it before the pipeline uses it.
"""

from __future__ import annotations

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Quantity (modifier) forms, as in "ọkùnrin márùn-ún" (five men).
QUANTITY_1_10 = ["", "kan", "méjì", "mẹ́ta", "mẹ́rin", "márùn-ún", "mẹ́fà", "méje", "mẹ́jọ",
                 "mẹ́sàn-án", "mẹ́wàá"]
# Ordinals, as in "orí kẹta" (chapter three, i.e. the third chapter).
ORDINAL_1_10 = ["", "kìíní", "kejì", "kẹta", "kẹrin", "karùn-ún", "kẹfà", "keje", "kẹjọ",
                "kẹsàn-án", "kẹwàá"]
# Unit stems used inside compounds (… lé …, … dín …, … lá).
STEM = {1: "mọ́kàn", 2: "méjì", 3: "mẹ́tà", 4: "mẹ́rìn", 5: "márùn"}
STEM_ORDINAL = {1: "kọkàn", 2: "kejì", 3: "kẹtà", 4: "kẹrìn", 5: "karùn"}
TEENS = {11: "mọ́kànlá", 12: "méjìlá", 13: "mẹ́tàlá", 14: "mẹ́rìnlá", 15: "mẹ́ẹ̀ẹ́dógún"}
TEENS_ORDINAL = {11: "kọkànlá", 12: "kejìlá", 13: "kẹtàlá", 14: "kẹrìnlá", 15: "kẹ̀ẹ́dógún"}
SPECIAL_25 = ("mẹ́ẹ̀ẹ́dọ́gbọ̀n", "kẹ̀ẹ́dọ́gbọ̀n")

BASES = {
    20: "ogún", 30: "ọgbọ̀n", 40: "ogójì", 50: "àádọ́ta", 60: "ọgọ́ta", 70: "àádọ́rin",
    80: "ọgọ́rin", 90: "àádọ́rùn-ún", 100: "ọgọ́rùn-ún", 110: "àádọ́fà", 120: "ọgọ́fà",
    130: "àádóje", 140: "ogóje", 150: "àádọ́jọ", 160: "ọgọ́jọ", 170: "àádọ́sàn-án",
    180: "ọgọ́sàn-án", 190: "àádọ́wàá", 200: "igba",
}
HUNDREDS = {
    100: "ọgọ́rùn-ún", 200: "igba", 300: "ọ̀ọ́dúnrún", 400: "irinwó", 500: "ẹ̀ẹ́dẹ́gbẹ̀ta",
    600: "ẹgbẹ̀ta", 700: "ẹ̀ẹ́dẹ́gbẹ̀rin", 800: "ẹgbẹ̀rin", 900: "ẹ̀ẹ́dẹ́gbẹ̀rún", 1000: "ẹgbẹ̀rún",
}

# Base words checked against common usage and model outputs; everything else is rule-built.
WELL_KNOWN = set(range(1, 16)) | {20, 25, 30, 40, 50, 60, 70, 80, 90, 100, 200, 1000}

_HIGH = {"o": "ó", "ọ": "ọ́", "a": "á", "e": "é", "ẹ": "ẹ́", "i": "í", "u": "ú"}


def linked(base: str) -> str:
    """The base word after "lé"/"dín": ogún → lógún, ọgbọ̀n → lọ́gbọ̀n, àádọ́ta → láàádọ́ta,
    igba → nígba."""
    if base.startswith("i"):
        return "n" + "í" + base[1:]
    if base.startswith("à"):
        return "láà" + base[1:]
    first = base[0]
    return "l" + _HIGH.get(first, first) + base[1:]


def yoruba(n: int, ordinal: bool = False) -> tuple[str, str]:
    """(Yoruba words, how they were made) for 1 ≤ n ≤ 200."""
    if not 1 <= n <= 200:
        raise ValueError(n)
    if n <= 10:
        return (ORDINAL_1_10 if ordinal else QUANTITY_1_10)[n], "basic word"
    if n <= 15:
        return (TEENS_ORDINAL if ordinal else TEENS)[n], "basic word"
    if n == 25:
        return SPECIAL_25[1 if ordinal else 0], "basic word"
    if n in BASES:
        return BASES[n], "basic word" if n in WELL_KNOWN else "base word (check)"
    stems = STEM_ORDINAL if ordinal else STEM
    lower = n // 10 * 10
    upper = lower + 10
    above = n - lower
    if 1 <= above <= 4 and lower >= 20:
        return f"{stems[above]}lé{linked(BASES[lower])}", f"{above} + {lower}"
    below = upper - n
    return f"{stems[below]}dín{linked(BASES[upper])}", f"{upper} − {below}"


def rows() -> list[dict]:
    out = []

    def add(number, kind, english, words, how, note=""):
        out.append({"number": number, "type": kind, "example_in_english": english,
                    "proposed_yoruba": words, "how_it_was_made": how,
                    "correct? (y/n)": "", "correction": "", "notes": note})

    for n in range(1, 201):
        words, how = yoruba(n)
        add(n, "quantity", f"ọkùnrin ___ = {n} {'man' if n == 1 else 'men'}", words, how)
    for n in range(1, 177):  # chapters go to 150 (Psalms); verses to 176 (Psalm 119)
        words, how = yoruba(n, ordinal=True)
        add(n, "ordinal (chapter/verse)", f"orí ___ = chapter {n}", words, how)
    for n, words in HUNDREDS.items():
        if n > 200:
            add(n, "round hundred", f"{n} years", words, "base word (check)")
    for k in range(2, 11):
        add(k * 1000, "round thousand", f"{k * 1000:,} men",
            f"ẹgbẹ̀rún {QUANTITY_1_10[k]}", f"1000 × {k} (modern style)",
            "Traditional words exist (e.g. ẹgbàá = 2000); which style should listeners hear?")
    add(1_000_000, "round large", "1,000,000 people", "mílíọ̀nù kan", "loanword (check)",
        "Or a traditional expression?")
    for year in (1947, 1960, 2000, 2026):
        add(year, "year (style question)", f"in {year}", "", "not drafted",
            "How should years be said in a sermon? Please write the form you'd use.")
    return out


REVIEW_COLUMNS = ("correct? (y/n)", "correction", "notes")


def keep_review(data: list[dict], path: Path) -> list[dict]:
    """Carry the reviewer's answers over when the table is regenerated."""
    if not path.exists():
        return data
    with open(path, newline="", encoding="utf-8-sig") as fh:
        old = {(r["number"], r["type"]): r for r in csv.DictReader(fh)}
    for row in data:
        prev = old.get((str(row["number"]), row["type"]))
        if prev and prev.get("proposed_yoruba") == row["proposed_yoruba"]:
            for col in REVIEW_COLUMNS:
                row[col] = prev.get(col, row[col])
    return data


def main() -> None:
    path = HERE / "yoruba_numbers_review.csv"
    data = keep_review(rows(), path)
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:  # BOM: opens cleanly in Excel
        w = csv.DictWriter(fh, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    print(f"{len(data)} rows → {path}")


if __name__ == "__main__":
    main()
