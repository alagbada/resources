from sermon_analysis.number_slots import fill, load_table, other_style, protect, style_for

TABLE = load_table()


def test_table_loads_reviewed_rows():
    assert TABLE[("quantity", 120)] == "ọgọ́fà"
    assert TABLE[("ordinal", 3)] == "kẹta"
    assert TABLE[("quantity", 5000)] == "ẹgbẹ̀rún márùn-ún"
    assert ("quantity", 1947) not in TABLE  # years were not drafted


def test_scripture_becomes_one_placeholder():
    plan = protect("Please turn to John 3:16.", TABLE)
    assert plan.render("hash") == "Please turn to John #1#."
    assert plan.render("num") == "Please turn to John NUMA."
    assert plan.slots[0]["yoruba"] == "orí kẹta, ẹsẹ kẹrìndínlógún"
    assert fill(plan, "Ẹ yí sí Jòhánù #1#.", "hash") == \
        "Ẹ yí sí Jòhánù orí kẹta, ẹsẹ kẹrìndínlógún."


def test_counts_and_fallback_text():
    plan = protect("Jesus fed 5,000 men with 5 loaves and 2 fish.", TABLE)
    assert plan.render("num") == "Jesus fed NUMA men with NUMB loaves and NUMC fish."
    assert plan.render(None) == "Jesus fed five thousand men with five loaves and two fish."
    yo = fill(plan, "Jésù fún ọkùnrin NUMA ní búrẹ́dì NUMB àti ẹja NUMC.", "num")
    assert yo == "Jésù fún ọkùnrin ẹgbẹ̀rún márùn-ún ní búrẹ́dì márùn-ún àti ẹja méjì."


def test_lost_or_repeated_placeholder_is_rejected():
    plan = protect("Moses was 120 years old.", TABLE)
    assert fill(plan, "Ọmọ ọdún mọ́kànlélógún ni Mósè.", "num") is None
    assert fill(plan, "NUMA NUMA", "num") is None


def test_numbers_outside_table_are_listed_not_protected():
    plan = protect("In 1947, 250 people gave $5 at 9:30am on the 3rd day.", TABLE)
    assert [s["yoruba"] for s in plan.slots] == ["kẹta"]
    assert set(plan.unreviewed) == {"1947", "250", "$5", "9:30am"}
    assert "nine thirty in the morning" in plan.render("hash")


def test_chapter_and_verse_words():
    plan = protect("Read Psalm 23, then chapter 5, verses 3 to 5.", TABLE)
    assert [s["yoruba"] for s in plan.slots] == ["orí kẹtàlélógún", "orí karùn-ún", "ẹsẹ kẹta sí karùn-ún"]


def test_styles():
    assert style_for("gguf") == "hash" and style_for("nllb") == "num"
    assert other_style("hash") == "num"
    plan = protect("No numbers here.", TABLE)
    assert not plan.slots and fill(plan, "Kò sí", "hash") == "Kò sí"


def test_count_moves_after_its_noun():
    plan = protect("Jesus fed 5,000 men with 5 loaves and 2 fish.", TABLE)
    yo = fill(plan, "Jésù fún #1# ọkùnrin ní #2# búrẹ́dì àti #3# ẹja.", "hash")
    assert yo == "Jésù fún ọkùnrin ẹgbẹ̀rún márùn-ún ní búrẹ́dì márùn-ún àti ẹja méjì."
    plan = protect("We started with 12 members.", TABLE)
    assert fill(plan, "A bẹ̀rẹ̀ pẹ̀lú #1# ọmọ ìjọ.", "hash") == "A bẹ̀rẹ̀ pẹ̀lú ọmọ ìjọ méjìlá."
    plan = protect("Moses was 120 years old.", TABLE)
    assert fill(plan, "Mósè jẹ́ ọmọ ọdún #1#.", "hash") == "Mósè jẹ́ ọmọ ọdún ọgọ́fà."


def test_ordinals_are_not_moved():
    plan = protect("On the 3rd day.", TABLE)
    assert fill(plan, "Ní #1# ọjọ́.", "hash") == "Ní kẹta ọjọ́."
