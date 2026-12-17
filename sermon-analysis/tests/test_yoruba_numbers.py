import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "translation"))

from yoruba_numbers import linked, rows, yoruba  # noqa: E402


def test_forms_seen_in_translator_output():
    # Forms AfriNLLB produced, which match the rules.
    assert yoruba(23)[0] == "mẹ́tàlélógún"
    assert yoruba(16, ordinal=True)[0] == "kẹrìndínlógún"
    assert yoruba(3, ordinal=True)[0] == "kẹta"


def test_rule_patterns():
    assert yoruba(21)[0] == "mọ́kànlélógún"
    assert yoruba(19)[0] == "mọ́kàndínlógún"
    assert yoruba(35)[0] == "márùndínlógójì"
    assert yoruba(51)[0] == "mọ́kànléláàádọ́ta"
    assert yoruba(25)[0] == "mẹ́ẹ̀ẹ́dọ́gbọ̀n"


def test_linked_forms():
    assert linked("ogún") == "lógún"
    assert linked("ọgbọ̀n") == "lọ́gbọ̀n"
    assert linked("àádọ́ta") == "láàádọ́ta"
    assert linked("igba") == "nígba"


def test_table_covers_scripture_range():
    data = rows()
    ordinals = {r["number"] for r in data if r["type"].startswith("ordinal")}
    assert ordinals == set(range(1, 177))
    assert all(r["proposed_yoruba"] for r in data if r["type"] == "quantity")
