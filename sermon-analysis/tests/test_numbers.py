import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sermon_analysis.numbers import cardinal, ordinal, spell_out_numbers as s  # noqa: E402


def test_cardinal_and_ordinal():
    assert cardinal(1947) == "one thousand nine hundred and forty-seven"
    assert cardinal(5000) == "five thousand"
    assert cardinal(1001) == "one thousand and one"
    assert ordinal(3) == "third" and ordinal(40) == "fortieth" and ordinal(21) == "twenty-first"


def test_scripture_references():
    assert s("Turn to John 3:16.") == "Turn to John chapter three verse sixteen."
    assert s("Read Psalm 23:1-6 now") == "Read Psalm chapter twenty-three verse one to six now"
    assert s("Matthew 5 is good") == "Matthew chapter five is good"


def test_money_percent_ordinals_times():
    assert s("about ₦50,000.") == "about fifty thousand naira."
    assert s("10% of it") == "ten percent of it"
    assert s("on the 3rd day") == "on the third day"
    assert s("at 9:30 next Sunday") == "at nine thirty next Sunday"
    assert s("at 10am on Monday") == "at ten in the morning on Monday"
    assert s("₦2.5m") == "two point five million naira"


def test_no_digits_left():
    text = s("In the 1950s, 2.5 million people and 120 men came on the 1st of May at 6 p.m.")
    assert not any(c.isdigit() for c in text), text
    assert "nineteen" not in text and "fifties" in text
