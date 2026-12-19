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
  Is Whisper or the Nigerian-trained SBPN model better for this preacher?
- What does their voice sound like (pitch, range), and which clean clips of it can be used
  to speak the translation **in the preacher's voice**, or in a **translator's voice**?

## Setup

Python 3.10+ and [ffmpeg](https://ffmpeg.org/) are needed.

```bash
cd sermon-analysis
pip install -r requirements.txt
```

The first run downloads the Whisper speech-recognition model from Hugging Face
(about 500 MB for `small`).

### Optional: SBPN (Nigerian-trained recogniser)

[SBPN](https://huggingface.co/ogunlao/SBPN_multilingual_base) is trained on Nigerian
English, Yoruba, Pidgin, Hausa and Igbo. It needs NVIDIA NeMo (several GB with PyTorch):

```bash
pip install --use-pep517 "antlr4-python3-runtime==4.9.3"   # avoids a build error on some Linux systems
pip install "nemo_toolkit[asr]"
```

**Licence:** CC BY-NC-SA 4.0, released for research use only. Fine for this analysis;
check with the author before using SBPN in live services.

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

## Translators' recordings

For the option of speaking the translation in a **translator's voice**, record your
Yoruba interpreters too (reading Yoruba text, or interpreting live), in their own folder,
and run with `--language yo`:

```bash
python analyze.py recordings_translators/ -o output_translators/ --language yo --sbpn base
```

For non-English recordings, voice clips are chosen by audio quality alone, since English
word confidence can't vouch for them. Whisper's Yoruba recognition is weak, so for these
recordings trust the audio, pitch, pause and SBPN language results more than Whisper's
transcript, sentence and vocabulary figures.

## Running

```bash
python analyze.py recordings/ -o output/
```

Useful options:

| Option | What it does |
|---|---|
| `--model medium` | More accurate recognition, slower. `small` is the default; `large-v3` is the most accurate |
| `--prompt "Adeyemi, Ọlọ́run, RCCG, Redemption Camp"` | Hints names and terms to the recogniser |
| `--no-langid` | Skip Whisper's Yoruba/Pidgin detection (faster) |
| `--sbpn base` | Also run SBPN (`large` is more accurate, slower): language map and Whisper comparison |
| `--language yo` | For Yoruba recordings, e.g. translators |
| `--clips 10` | Export more voice clips (default 5) |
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
    voice_clips/*.wav        ← clean clips of this speaker, for voice cloning/conversion
    sbpn_transcript.txt      ← SBPN's transcript with a language tag per chunk (with --sbpn)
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
| Voice | median pitch, pitch range, minutes of clean speech, clean reference clips | speaking the translation in the preacher's or translator's voice |
| SBPN | language of each chunk, disagreement with Whisper, most-different passages, error rate of each vs reference | choosing the recogniser; handling code-switching |

## Not yet measured

The **Yoruba ÷ English duration ratio** (how much longer the Yoruba version takes to say)
needs the translation and Yoruba voice stages. `english_sentences.txt` is the input for
that next step.

## Live interpreter: speak and hear Yoruba as you go

`live.py` runs on your own computer. Open the page, press **Start**, and speak English; after
each sentence (when you pause) the Yoruba appears on screen and plays.

**Set up once** (Windows, Mac or Linux, with Python 3.10 or newer):

```bash
git clone https://github.com/alagbada/resources.git
cd resources/sermon-analysis
python -m venv .venv
# Windows: .venv\Scripts\activate      Mac/Linux: source .venv/bin/activate
pip install -r requirements-live.txt
```

With an NVIDIA graphics card, also install the GPU build of PyTorch (pick your system at
pytorch.org) and, for AfriqueGemma, `llama-cpp-python` with CUDA (see requirements-live.txt).

**Run:**

```bash
python live.py                         # then open http://localhost:8765 in Chrome or Edge
python live.py --translator afrinllb   # fastest; fine on a laptop without a GPU
python live.py --pause 0.45            # your sentence-end pause (analyze.py measures it)
python live.py --simulate sermon.m4a   # test with a recording, at real speed, no microphone
```

The first run downloads the models (about 1–2 GB with AfriNLLB; add 8 GB for AfriqueGemma).
After that it works without internet.

- **Use earphones.** If the Yoruba comes out of the speakers, the microphone hears it too.
- **Delay:** the Yoruba is ready about 3–5 s after you stop speaking on a laptop CPU (measured
  on a 4-core cloud machine with AfriNLLB), and should be about 1.5–2 s on an NVIDIA GPU.
- **Saved sessions:** every session's audio and sentences are saved in `recordings/live/`
  (never pushed to GitHub), so you can run `analyze.py` and `interpret.py` on them later.
- **Phones on the same Wi-Fi:** run with `--host 0.0.0.0`. Phones need HTTPS to use their
  microphone (`--cert` and `--key`); listening only works over plain HTTP.

## Interpreting a recording into Yoruba (prototype)

`interpret.py` runs the whole chain on a recording: Whisper → sentences (long ones split)
→ reviewed Yoruba numbers protected as placeholders (`translation/yoruba_numbers_review.csv`, see `translation/NUMBERS_REVIEW.md`) → English→Yoruba translation → reviewed numbers inserted → tone-mark, glossary and number checks → Yoruba voice
(Meta MMS-TTS) → a simulation of what a live listener would hear, and when.

```bash
pip install llama-cpp-python          # for the default AfriqueGemma-12B translator
python interpret.py my_recording.m4a -o interpretations/
python interpret.py my_recording.m4a -o interpretations/ --translator afrinllb   # fast
```

- Sentences end at the recogniser's punctuation **or at the speaker's own sentence-end
  pause**, measured from the recording (`--pause auto`, the default; or `--pause 0.5`, or
  `--pause off`). The same pause is used as the live "end of sentence" wait.
- `translation/corrections.tsv`: confirmed wrong → right Yoruba (e.g. yíyìn → yíyin),
  fixed in every translation before the voice speaks it.

Outputs: `live_simulation.wav` (English quietly underneath, Yoruba at live timings),
`yoruba_earpiece.wav`, `yoruba_only.wav`, `yoruba.srt`/`english.srt` captions, and
`report.md` with every sentence side by side, the warnings, the live delays and the
**Yoruba ÷ English speech-length ratio**. Live delays assume a GPU PC; adjust with
`--latency-…`. On a CPU, AfriqueGemma-12B takes ~15 s per sentence, so the run itself
is much slower than real time.

Not yet included: scripture lookup, the preacher's or translator's own voice, and
Yoruba/Pidgin pass-through.

## Voice options for the translated speech

The pipeline is planned to offer listeners a choice of voice:

| Option | How it's built | Data needed |
|---|---|---|
| **Preacher's voice** | Yoruba TTS, then voice conversion into the preacher's voice (zero-shot from a few clips, or a small model trained per preacher) | `voice_clips/` for zero-shot; ~10–30 min of clean speech to train |
| **Translator's voice** | Yoruba TTS fine-tuned directly on a native Yoruba speaker: tones and pronunciation come out natively | ideally several hours of the translator reading Yoruba |
| **Stock Yoruba voice** | an off-the-shelf Yoruba TTS voice | none |

Voice copies can be misused: get written consent from every preacher and translator,
tell listeners when a voice is AI-generated, and keep voice clips private
(they are excluded from git with the rest of `output/`).

## Tests

```bash
python -m pytest tests
```
