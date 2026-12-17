import csv
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("compare", ROOT / "translation" / "compare.py")
compare = importlib.util.module_from_spec(spec)
sys.modules["compare"] = compare
spec.loader.exec_module(compare)

GLOSSARY = [("God", "Ọlọ́run"), ("Holy Spirit", "Ẹ̀mí Mímọ́"), ("Spirit", "Ẹ̀mí")]


def test_diacritic_share():
    assert compare.diacritic_share("Ọlọ́run dára") == 1.0
    assert compare.diacritic_share("Olorun dara") == 0.0
    assert compare.diacritic_share("") is None


def test_glossary_exact_and_without_tones():
    r = compare.glossary_check("God is good", "Ọlọ́run dára", GLOSSARY)
    assert r == [{"en": "God", "yo": "Ọlọ́run", "exact": True, "without_tones": True}]
    r = compare.glossary_check("God is good", "Olorun dara", GLOSSARY)
    assert r[0]["exact"] is False and r[0]["without_tones"] is True


def test_glossary_prefers_longer_term():
    r = compare.glossary_check("The Holy Spirit is here", "Ẹ̀mí Mímọ́ wà níbí", GLOSSARY)
    assert [x["en"] for x in r] == ["Holy Spirit"]


def test_leakage_and_failures():
    assert compare.english_leakage("trust the promises", "the promises") == 0.5
    m = compare.measure("God is good", "God is good", GLOSSARY)
    assert m["copied"]
    assert compare.is_looping("a b c a b c a b c")


def test_load_sentences_from_analysis_folder(tmp_path):
    d = tmp_path / "pastor" / "sermon"
    d.mkdir(parents=True)
    (d / "english_sentences.txt").write_text("Too short.\nThis sentence is long enough to use.\n")
    assert compare.load_sentences(tmp_path, None, 1) == ["This sentence is long enough to use."]


def test_score(tmp_path, capsys):
    (tmp_path / "rating_key.csv").write_text("item,sentence_id,model\n1,1,a\n2,1,b\n")
    sheet = tmp_path / "sheet.csv"
    with open(sheet, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["item", "english", "yoruba", "rating", "tone_marks_ok", "notes"])
        w.writerow([1, "x", "y", "3", "y", ""])
        w.writerow([2, "x", "z", "1", "n", ""])

    class Args:
        folder = tmp_path
        sheets = [sheet]

    assert compare.cmd_score(Args) == 0
    out = capsys.readouterr().out
    assert out.index("| a |") < out.index("| b |")


def test_looping_detects_hyphenated_repeats():
    assert compare.is_looping("ogójì-dín-dín-dín-dín-dín")
    assert not compare.is_looping("ọgọ́rùn-ún márùn-ún ọdún")


def test_corrections_whole_words_only():
    fixed, notes = compare.apply_corrections("Yíyìn Ọlọ́run, nípa yíyìn", [("yíyìn", "yíyin")])
    assert fixed == "Yíyin Ọlọ́run, nípa yíyin" and len(notes) == 2
    assert compare.apply_corrections("àyíyìnká", [("yíyìn", "yíyin")])[0] == "àyíyìnká"
