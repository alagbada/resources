import numpy as np

from sermon_analysis import live

SR = live.SR


def energy_vad(audio, _opts):
    """Stand-in for Silero: 'speech' wherever the signal is loud (10 ms frames)."""
    frame = SR // 100
    loud = [np.abs(audio[i:i + frame]).mean() > 0.05 for i in range(0, len(audio), frame)]
    out, start = [], None
    for k, on in enumerate(loud + [False]):
        if on and start is None:
            start = k * frame
        elif not on and start is not None:
            out.append({"start": start, "end": min(len(audio), k * frame)})
            start = None
    return out


def stream(pattern, pause=0.5, max_seconds=15.0):
    """pattern: [(seconds, loud?)…] fed in 0.1 s chunks; returns cut (start, end) times."""
    audio = np.concatenate([np.full(int(s * SR), 0.3 if on else 0.0, dtype=np.float32)
                            for s, on in pattern])
    ep = live.Endpointer(pause=pause, max_seconds=max_seconds, vad=energy_vad)
    cuts = []
    for i in range(0, len(audio), SR // 10):
        cuts += ep.feed(audio[i:i + SR // 10])
    cuts += ep.flush()
    return [(round(a, 1), round(b, 1)) for a, b, _ in cuts]


def test_cuts_at_pauses_not_short_gaps():
    # speech 2 s, short gap 0.2 s, speech 1 s, pause 0.8 s, speech 1.5 s, silence
    cuts = stream([(0.5, False), (2, True), (0.2, False), (1, True), (0.8, False),
                   (1.5, True), (1, False)])
    assert cuts == [(0.5, 3.7), (4.5, 6.0)]


def test_long_unbroken_speech_is_cut():
    cuts = stream([(12, True), (0.3, False), (10, True), (1, False)], max_seconds=15)
    assert len(cuts) == 2 and cuts[0][1] == 12.0


def test_unfinished_speech_is_flushed():
    assert stream([(1, True)]) == [(0.0, 1.0)]
