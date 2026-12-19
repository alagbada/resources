"""English → Yoruba translation with every safeguard, for live use.

Wraps a translator from translation/compare.py with:
  - reviewed Yoruba numbers (placeholders, other style, then spelled-out English fallback)
  - the glossary and examples (prompted translators)
  - confirmed corrections (translation/corrections.tsv)
"""

from __future__ import annotations

from pathlib import Path

from . import number_slots, pipeline

HERE = Path(__file__).resolve().parent.parent / "translation"


class YorubaTranslator:
    def __init__(self, key: str, device: str = "cpu",
                 glossary: Path = HERE / "glossary.tsv", examples: Path = HERE / "examples.tsv",
                 corrections: Path = HERE / "corrections.tsv", numbers: Path = number_slots.TABLE):
        self.compare = pipeline.load_compare()
        read = lambda p: self.compare.read_tsv(p) if p.exists() else []  # noqa: E731
        self.glossary, self.examples, self.corrections = read(glossary), read(examples), read(corrections)
        self.table = number_slots.load_table(numbers) if numbers.exists() else {}
        self.key = key
        self.style = number_slots.style_for(self.compare.MODELS[key]["kind"])
        self.tr = self.compare.Translator(key, self.glossary, self.examples, device)

    def translate(self, english: str) -> dict:
        """One sentence → {"yoruba", "mt_input", "numbers", "numbers_not_in_table",
        "number_fallback", "corrected", "glossary_missed"}."""
        plan = number_slots.protect(english, self.table)
        styles = (self.style, number_slots.other_style(self.style), None) if plan.slots else (None,)
        for style in styles:
            mt_input = plan.render(style)
            raw = self.tr.translate([mt_input])[0][0]
            yoruba = number_slots.fill(plan, raw, style)
            if yoruba is not None:
                break
        # Spelled-out numbers can send a translator into a loop: retry with the digits.
        if style is None and mt_input != english and self.compare.is_looping(yoruba):
            mt_input, yoruba = english, self.tr.translate([english])[0][0]
        yoruba, corrected = self.compare.apply_corrections(yoruba, self.corrections)
        missed = [x["en"] for x in self.compare.glossary_check(english, yoruba, self.glossary)
                  if not x["exact"]]
        return {"yoruba": yoruba, "mt_input": mt_input, "numbers": plan.slots,
                "numbers_not_in_table": plan.unreviewed,
                "number_fallback": bool(plan.slots) and style is None,
                "corrected": corrected, "glossary_missed": missed}

    def close(self):
        self.tr.close()
