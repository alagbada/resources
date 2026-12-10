import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sermon_analysis import audio, content, speech  # noqa: E402


def seg(text, start=0.0, words=None):
    return {"start": start, "end": start + 5, "text": text, "words": words or []}


def w(word, start, end, prob=0.9):
    return {"word": word, "start": start, "end": end, "prob": prob}


# ----------------------------------------------------------- scripture


def refs(text):
    return [r["reference"] for r in content.find_scripture([seg(text)])]


def test_scripture_numeric():
    assert refs("Turn with me to John 3:16 this morning.") == ["John 3:16"]


def test_scripture_spoken_numbers():
    assert refs("Romans chapter eight verse twenty eight says") == ["Romans 8:28"]


def test_scripture_numbered_book_and_range():
    assert refs("Read First Corinthians 13 verses 4 to 7") == ["1 Corinthians 13:4-7"]
    assert refs("2 Timothy 1:7") == ["2 Timothy 1:7"]


def test_scripture_psalm_normalised():
    assert refs("Psalm 23 verse 1") == ["Psalms 23:1"]
    assert refs("Psalm one hundred and nineteen verse one hundred and five") == ["Psalms 119:105"]


def test_scripture_ignores_plain_names():
    assert refs("Mark 2 people went home and James 3 times said no") == []


def test_words_to_number():
    assert content.words_to_number("twenty-eight") == 28
    assert content.words_to_number("one hundred and five") == 105
    assert content.words_to_number("banana") is None


# ----------------------------------------------------------- other content


def test_call_response():
    cr = content.find_call_response([seg("Somebody say amen! Amen. Turn to your neighbour.")])
    assert cr["calls"]["say amen / somebody say"] == 1
    assert cr["calls"]["turn to your neighbour"] == 1
    assert cr["exclamations"]["amen"] == 2


def test_wer():
    assert content.word_error_rate("the grace of God", "the grace of God")["wer"] == 0
    assert content.word_error_rate("the grace of God", "a grace of God")["wer"] == 0.25


def test_language_mixing():
    windows = [
        {"start": 0, "end": 30, "language": "en", "prob": 0.95},
        {"start": 30, "end": 40, "language": "yo", "prob": 0.8},
    ]
    mix = content.language_mixing(windows)
    assert abs(mix["other_language_share"] - 0.25) < 1e-9
    assert mix["other_languages_sec"] == {"yo": 10}


def test_frequent_phrases():
    words = [w(t, i, i + 0.5) for i, t in enumerate("God is good all the time".split() * 3)]
    phrases = content.frequent_phrases([seg("", words=words)])
    assert any("god is good" in p["phrase"] for p in phrases)


# ----------------------------------------------------------- delivery


def test_syllables():
    assert speech.count_syllables("salvation") == 3
    assert speech.count_syllables("grace") == 1
    assert speech.count_syllables("Hallelujah!") == 4


def test_sentence_boundary_analysis():
    # Two sentences; the long pause comes after the first sentence end.
    words = [
        w("God", 0.0, 0.3), w("is", 0.35, 0.5), w("good.", 0.55, 0.9),
        w("He", 1.9, 2.1), w("is", 2.15, 2.3), w("faithful.", 2.35, 2.9),
    ]
    gaps = speech.gaps_with_boundaries(words)
    table = {r["threshold_ms"]: r for r in speech.boundary_table(gaps)}
    assert table[500]["precision"] == 1.0
    assert table[500]["recall"] == 1.0
    sentences = speech.split_sentences(words)
    assert [s["words"] for s in sentences] == [3, 3]


def test_delivery_analyze_runs():
    words = [w(f"word{i}{'.' if i % 8 == 7 else ''}", i * 0.4, i * 0.4 + 0.3) for i in range(300)]
    m = speech.analyze([seg("", words=words)], duration=120, speech_time=110)
    assert m["word_count"] == 300
    assert 140 < m["rate"]["wpm_overall"] < 160
    assert m["sentences"]["count"] == 38


# ----------------------------------------------------------- audio


def test_audio_metrics_on_synthetic_signal():
    sr = audio.SAMPLE_RATE
    t = np.arange(sr * 10) / sr
    rng = np.random.default_rng(0)
    sig = 0.001 * rng.standard_normal(len(t))  # quiet noise floor
    sig[: sr * 5] += 0.3 * rng.standard_normal(sr * 5)  # "speech" for 5 s
    sig = np.clip(sig, -1, 1).astype(np.float32)
    m = audio.analyze(sig, [(0.0, 5.0)])
    assert abs(m["speech_ratio"] - 0.5) < 1e-6
    assert m["snr_db"] > 40
    assert m["clipping_fraction"] < 0.01


# ----------------------------------------------------------- voice and SBPN helpers


def test_pitch_of_synthetic_voice():
    from sermon_analysis import voice

    sr = audio.SAMPLE_RATE
    t = np.arange(sr * 3) / sr
    # Harmonic-rich tone at 140 Hz, like a low male voice.
    sig = sum(0.2 / k * np.sin(2 * np.pi * 140 * k * t) for k in range(1, 6)).astype(np.float32)
    p = voice.pitch_profile(sig, [(0.0, 3.0)])
    assert p["measured"]
    assert abs(p["median_hz"] - 140) < 3


def test_reference_clip_selection_spreads_out():
    from sermon_analysis import voice

    segs = [
        {"start": i * 30.0, "end": i * 30.0 + 8, "text": "x", "no_speech_prob": 0.0,
         "words": [w("word", i * 30.0 + k, i * 30.0 + k + 0.5, 0.95) for k in range(10)]}
        for i in range(10)
    ]
    clips = voice.pick_reference_clips(segs, [-15.0] * 400, count=3)
    assert len(clips) == 3
    starts = [c["start"] for c in clips]
    assert all(b - a > 60 for a, b in zip(starts, starts[1:]))


def test_sbpn_parse_output():
    from sermon_analysis import sbpn

    assert sbpn.parse_output("<yo> ẹ kú àárọ̀") == ("yo", "ẹ kú àárọ̀")
    assert sbpn.parse_output("<|en|> grace and peace") == ("en", "grace and peace")
    assert sbpn.parse_output("pcm how una dey") == ("pcm", "how una dey")
    assert sbpn.parse_output("no tag here") == (None, "no tag here")


def test_sbpn_chunking():
    from sermon_analysis import sbpn

    chunks = sbpn.make_chunks([(0, 5), (5.5, 12), (12.2, 30), (40, 41), (50, 50.3)])
    assert all(e - s <= sbpn.CHUNK_MAX_SEC + 1e-9 for s, e in chunks)
    assert (50, 50.3) not in chunks  # too short
    assert chunks[0][0] == 0


def test_wer_treats_digits_and_spoken_numbers_alike():
    assert content.word_error_rate("in 1947 George Marshall", "in nineteen forty seven george marshall")["wer"] == 0
    assert content.number_to_words(105) == ["one", "hundred", "five"]
    assert content.number_to_words(2005) == ["two", "thousand", "five"]


def test_language_independent_clip_selection():
    from sermon_analysis import voice

    speech = [(i * 70.0 + k * 2.0, i * 70.0 + k * 2.0 + 1.8) for i in range(4) for k in range(5)]
    clips = voice.pick_clips_from_speech(speech, [-15.0] * 400, count=3)
    assert len(clips) == 3
    assert all(6 <= c["duration_sec"] <= 15 for c in clips)
