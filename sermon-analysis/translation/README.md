# English → Yoruba translation comparison (open-source models)

Translates the same sermon sentences with several open-source models, measures them
automatically, and produces a blind rating sheet for native Yoruba speakers. The ratings,
not the automatic numbers, should decide which model the live pipeline uses.

## Models

| Key | Model | Licence | Notes |
|---|---|---|---|
| `afrinllb` | [AfriNLP/AfriNLLB](https://huggingface.co/AfriNLP/AfriNLLB-12enc-12dec-full-ft-kd) | CC BY-NC 4.0 (non-commercial) | NLLB fine-tuned for 15 African language pairs; small and fast |
| `nllb-600m`, `nllb-1.3b` | [Meta NLLB-200](https://huggingface.co/facebook/nllb-200-distilled-1.3B) | CC BY-NC 4.0 (non-commercial) | 200 languages |
| `madlad-3b` | [Google MADLAD-400](https://huggingface.co/google/madlad400-3b-mt) | Apache 2.0 (any use) | 400+ languages |
| `m2m100-1.2b` | [Meta M2M-100](https://huggingface.co/facebook/m2m100_1.2B) | MIT (any use) | older baseline |
| `afriquegemma-4b`, `afriquegemma-12b` | [McGill AfriqueGemma](https://huggingface.co/McGill-NLP/AfriqueGemma-4B) | CC BY 4.0, plus Gemma terms of use | Gemma 3 adapted to 20 African languages. A base model, so it is prompted with example translations and the glossary terms in each sentence. Full 12B needs ~24 GB RAM or a GPU |
| `afriquegemma-12b-q4` | [AfriqueGemma-12B, 4-bit GGUF](https://huggingface.co/mradermacher/AfriqueGemma-12B-i1-GGUF) | as above | the 12B model compressed to 7.9 GB; runs on an ordinary computer via llama.cpp (`pip install llama-cpp-python`) |

Default run: `afrinllb nllb-1.3b madlad-3b afriquegemma-4b`.

**Licences:** "non-commercial" models are fine for evaluation and probably for a church's
own non-commercial use, but check before building anything that is sold or licensed.
MADLAD-400 and M2M-100 allow any use.

## Setup

```bash
pip install torch transformers sentencepiece
```

Models download from Hugging Face on first use (about 30 GB for the default four).
On a 4-core CPU the seq2seq models take a few seconds per sentence; AfriqueGemma-4B is
much slower on CPU. A GPU (`--device cuda`) makes all of them fast.

## Before running: correct the starter files

- `glossary.tsv`: agreed Yoruba terms for church vocabulary.
- `examples.tsv`: example translations shown to AfriqueGemma.

Both are **starter drafts, not yet checked by a native speaker**. Have a fluent Yoruba
speaker in the church correct them and add your own terms: the glossary also measures
how consistently each model uses the agreed words.

## Running

```bash
# Bundled sermon-style sentences
python translation/compare.py run -o translation_output/

# Real sentences from your analysed sermons (samples 60 by default)
python translation/compare.py run -o translation_output/ --input output/ --limit 80

# Pick models
python translation/compare.py run -o translation_output/ --models afrinllb madlad-3b
```

Translations are cached per model, so re-running to add a model or regenerate the report
only translates what is new.

## Outputs

| File | What it is |
|---|---|
| `summary.md` | per-model measurements and a side-by-side sample |
| `translations.csv` | every sentence with each model's translation |
| `rating_sheet.csv` | shuffled, model names hidden, for raters |
| `rating_key.csv` | which model made each rated row: **keep away from raters** |

Automatic measurements: speed, share of tone-marked words (near 0% means tones were
dropped), glossary terms used, English words left untranslated, Yoruba-to-English word
ratio (a first estimate of how much longer Yoruba speech will be), and failures
(empty, copied, looping output).

## Native-speaker ratings

1. Give `rating_sheet.csv` to 3–5 fluent Yoruba speakers (Excel and Google Sheets open it).
2. Each rates every row: **3** correct and natural, **2** understandable but awkward,
   **1** wrong or misleading; plus whether tone marks are right (y/n).
3. Score all sheets together:

```bash
python translation/compare.py score translation_output/ ratings_ade.csv ratings_bisi.csv
```
