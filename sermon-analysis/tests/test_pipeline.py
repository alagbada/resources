import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sermon_analysis import pipeline  # noqa: E402


def w(word, start):
    return {"word": word, "start": start, "end": start + 0.3, "prob": 0.9}


def test_segment_splits_long_sentences_at_a_comma():
    words = [w(f"w{i}" + ("," if i == 14 else ""), i * 0.4) for i in range(40)] + [w("end.", 16.0)]
    parts = pipeline.segment([{"words": words}], max_words=25)
    assert len(parts[0]) == 15  # cut after the comma
    assert all(len(p) <= 25 for p in parts)
    assert sum(len(p) for p in parts) == 41


def test_simulate_live_queues_overlapping_sentences():
    sents = [
        {"en_end": 5.0, "yo_duration": 6.0},
        {"en_end": 7.0, "yo_duration": 2.0},  # ready at 10, but the first plays until 14
    ]
    pipeline.simulate_live(sents, {"all": 3.0}, gap=0.25)
    assert sents[0]["play_start"] == 8.0
    assert sents[1]["play_start"] == 14.25
    assert abs(sents[1]["waited_for_previous"] - 4.25) < 1e-9


def test_srt_time():
    assert pipeline.srt_time(3723.5) == "01:02:03,500"


def test_voice_text_keeps_under_dots_and_tone_marks():
    """The MMS Yoruba vocabulary has ẹ ọ ṣ and the two tone marks as separate characters."""
    from sermon_analysis.pipeline import YorubaVoice

    voice = YorubaVoice.__new__(YorubaVoice)  # no model download needed
    voice.vocab = set(" '-abdefghijklmnoprstuwy|àáèéìíòóùúńǹ\u0300\u0301ṣẹọ—")
    assert voice.clean("Halẹ̀lúyà.") == "halẹ̀lúyà"
    assert voice.clean("Ọlọ́run, Ẹ̀mí Mímọ́ ṣe é!") == "ọlọ́run ẹ̀mí mímọ́ ṣe é"
    assert voice.clean("sọ̀rọ̀ 12") == "sọ̀rọ̀"


def _w(word, start, end):
    return {"word": " " + word, "start": start, "end": end, "probability": 0.9}


def test_pause_measured_and_used_to_split_unpunctuated_sentences():
    words = [_w("Praise", 0.0, 0.5), _w("the", 0.5, 0.8), _w("Lord.", 0.8, 1.2),
             _w("Hallelujah.", 1.7, 2.3), _w("Today", 3.3, 3.6), _w("we", 3.6, 3.8),
             _w("praise", 3.8, 4.2), _w("God", 4.2, 4.5), _w("I", 5.2, 5.3), _w("am", 5.3, 5.5),
             _w("here.", 5.5, 5.9)]
    pause, gaps = pipeline.sentence_end_pause([{"words": words}])
    assert gaps == [0.5, 1.0] and 0.45 < pause < 0.5
    assert len(pipeline.segment([{"words": words}], pause=None)) == 3
    parts = pipeline.segment([{"words": words}], pause=pause)
    assert [pipeline.text_of(p) for p in parts] == [
        "Praise the Lord.", "Hallelujah.", "Today we praise God", "I am here."]
