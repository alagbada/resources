# Sermon analysis

Measures how preachers actually speak, so that a live **English → Yoruba
speech-to-speech** translation pipeline can be tuned with real numbers instead of guesses.

It answers questions like:

- How fast do they speak on average, and in their fastest minute?
- How long are their pauses, and how long a pause reliably means "sentence finished"?
  This sets how long the translator waits before translating.
- How long are their sentences, and so how much delay is unavoidable?
- Is the audio clipped, noisy, or playing music under the sermon?
- How often do they switch into Yoruba or Pidgin mid-sermon?
- Which Bible references, names, catchphrases and call-and-response lines recur?
  These feed the translation glossary.
- How accurate is speech recognition on their voice (if you supply a hand-checked transcript)?

## Setup

Python 3.10+ and [ffmpeg](https://ffmpeg.org/) are needed.

```bash
cd sermon-analysis
pip install -r requirements.txt
```

The first run downloads the Whisper speech-recognition model from Hugging Face
(about 500 MB for `small`).

## Adding recordings

Put one folder per preacher under `recordings/`. The folder name becomes the preacher's
name in the reports:

```
recordings/
  pastor_adeyemi/
    2026-11-02_sunday.mp3
    2026-11-09_sunday.wav
    2026-11-09_sunday.ref.txt   ← optional hand-corrected transcript, for accuracy
  pastor_okafor/
    midweek_service.m4a
```

- **Best source:** the soundboard feed, since that is what the live translator will hear.
  Recordings from YouTube or Facebook are fine for a first look.
- **Format:** anything ffmpeg reads (wav, mp3, m4a, flac, ogg, mp4, …). WAV or FLAC,
  16 kHz or higher, is ideal.
- **Amount:** 2–3 full sermons per preacher, from 3–5 preachers.
- **Consent:** ask the preachers before recording or storing their sermons.

`recordings/` and `output/` are in `.gitignore`, so sermons are never pushed to GitHub.

## Running

```bash
python analyze.py recordings/ -o output/
```

Useful options:

| Option | What it does |
|---|---|
| `--model medium` | More accurate recognition, slower. `small` is the default; `large-v3` is the most accurate |
| `--prompt "Adeyemi, Ọlọ́run, RCCG, Redemption Camp"` | Hints names and terms to the recogniser |
| `--no-langid` | Skip Yoruba/Pidgin detection (faster) |
| `--force` | Re-transcribe even if a cached transcript exists |
| `--device cuda --compute-type float16` | Use an NVIDIA GPU |

On a 4-core laptop CPU, the `small` model processes a 30-minute sermon in about
10–20 minutes. Transcripts are cached, so re-running to regenerate reports is fast.

## Output

```
output/
  summary.md                 ← start here: all preachers side by side
  summary.csv                ← one row per recording, for spreadsheets
  <preacher>/<recording>/
    report.md                ← findings and pipeline recommendations
    charts/*.png             ← loudness, speaking rate, pauses, sentence length, language
    transcript.txt           ← timestamped English transcript
    english_sentences.txt    ← sentence per line, ready for translation tests
    metrics.json             ← every number, machine-readable
    transcript.json          ← cached recognition output with word timings
```

Each `report.md` starts with **"What this means for the translation pipeline"**: suggested
end-of-sentence pause, unavoidable delay, required throughput, and audio fixes.

## What is measured

| Area | Measurements | Used for |
|---|---|---|
| Audio | format, speech level, background level, SNR, clipping, loudness range, shouting, music in pauses | audio cleanup before recognition |
| Rate | words/min overall and while speaking, syllables/s, per-minute and 15-s bursts | throughput the Yoruba voice must keep up with |
| Pauses | length distribution, pauses per minute, pause after sentence ends | segmentation rules |
| Sentence ends | for each pause length, how often it really is a sentence end | the "wait this long, then translate" setting |
| Sentences | length in words and seconds, share over 25 words, longest examples | built-in delay, forced-split rules |
| Disfluency | fillers, repeated words | cleanup before translation |
| Recognition | confidence, low-confidence words, word error rate vs. reference | choosing the recogniser, custom vocabulary |
| Language | language of each ~10-s stretch | handling Yoruba/Pidgin code-switching |
| Content | Bible references, call-and-response, recurring phrases, names and religious terms | glossary, scripture lookup, fixed translations |

## Not yet measured

The **Yoruba ÷ English duration ratio** (how much longer the Yoruba version takes to say)
needs the translation and Yoruba voice stages. `english_sentences.txt` is the input for
that next step.

## Tests

```bash
python -m pytest tests
```
