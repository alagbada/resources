#!/usr/bin/env python3
"""Compare open-source English → Yoruba translation models on sermon sentences.

    python translation/compare.py run   -o translation_output/ [--models ...] [--input ...]
    python translation/compare.py score translation_output/ rating_sheet_filled.csv

`run` translates the same sentences with each model and writes:
  translations.csv   one row per sentence, one column per model
  summary.md         automatic measurements per model (speed, tone marks, length,
                     glossary use, English left untranslated, failures)
  rating_sheet.csv   shuffled, model names hidden: for native Yoruba speakers to rate
  rating_key.csv     which model produced each rated row (keep this away from raters)

`score` reads the filled-in rating sheet and reports each model's ratings.

Input: a text file with one English sentence per line, or an analysis output folder
(every english_sentences.txt inside it is pooled and sampled). Default: the bundled
sermon-style test sentences.
"""

from __future__ import annotations

import argparse
import csv
import gc
import os
import random
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent

MODELS = {
    "afrinllb": {
        "kind": "nllb", "repo": "AfriNLP/AfriNLLB-12enc-12dec-full-ft-kd",
        "licence": "CC BY-NC 4.0 (non-commercial)", "size": "~0.6B",
        "note": "NLLB fine-tuned for 15 African language pairs",
    },
    "nllb-600m": {
        "kind": "nllb", "repo": "facebook/nllb-200-distilled-600M",
        "licence": "CC BY-NC 4.0 (non-commercial)", "size": "0.6B", "note": "Meta, 200 languages",
    },
    "nllb-1.3b": {
        "kind": "nllb", "repo": "facebook/nllb-200-distilled-1.3B",
        "licence": "CC BY-NC 4.0 (non-commercial)", "size": "1.3B", "note": "Meta, 200 languages",
    },
    "madlad-3b": {
        "kind": "madlad", "repo": "google/madlad400-3b-mt",
        "licence": "Apache 2.0 (any use)", "size": "3B", "note": "Google, 400+ languages",
    },
    "m2m100-1.2b": {
        "kind": "m2m", "repo": "facebook/m2m100_1.2B",
        "licence": "MIT (any use)", "size": "1.2B", "note": "Meta, older baseline",
    },
    "afriquegemma-4b": {
        "kind": "causal", "repo": "McGill-NLP/AfriqueGemma-4B",
        "licence": "CC BY 4.0, plus Gemma terms of use", "size": "4B",
        "note": "Gemma 3 adapted to 20 African languages; prompted with examples and glossary",
    },
    "afriquegemma-12b": {
        "kind": "causal", "repo": "McGill-NLP/AfriqueGemma-12B",
        "licence": "CC BY 4.0, plus Gemma terms of use", "size": "12B",
        "note": "larger version; needs ~24 GB RAM or a GPU",
    },
    "afriquegemma-12b-q4": {
        "kind": "gguf", "repo": "mradermacher/AfriqueGemma-12B-i1-GGUF",
        "file": "AfriqueGemma-12B.i1-Q4_K_M.gguf",
        "licence": "CC BY 4.0, plus Gemma terms of use", "size": "12B (4-bit)",
        "note": "AfriqueGemma-12B compressed to 4 bits (7.9 GB); runs on a CPU via llama.cpp. "
                "Needs: pip install llama-cpp-python",
    },
}
DEFAULT_MODELS = ["afrinllb", "nllb-1.3b", "madlad-3b", "afriquegemma-4b"]


# ------------------------------------------------------------------ inputs


def read_tsv(path: Path) -> list[tuple[str, str]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) >= 2:
            rows.append((parts[0].strip(), unicodedata.normalize("NFC", parts[1].strip())))
    return rows


def load_sentences(path: Path, limit: int | None, seed: int) -> list[str]:
    if path.is_dir():
        lines = []
        for f in sorted(path.rglob("english_sentences.txt")):
            lines += f.read_text(encoding="utf-8").splitlines()
    else:
        lines = path.read_text(encoding="utf-8").splitlines()
    sents = []
    for s in lines:
        s = " ".join(s.split())
        if s and not s.startswith("#") and 3 <= len(s.split()) <= 45:
            sents.append(s)
    sents = list(dict.fromkeys(sents))  # de-duplicate, keep order
    if limit and len(sents) > limit:
        sents = random.Random(seed).sample(sents, limit)
    return sents


# ------------------------------------------------------------------ measurements


def strip_marks(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text)
                   if not unicodedata.combining(c))


def has_marks(word: str) -> bool:
    return any(unicodedata.combining(c) for c in unicodedata.normalize("NFD", word))


_LETTER = r"(?:[^\W\d_]|[\u0300-\u036f])"  # letters plus combining tone marks (ọ́ = ọ + ◌́)
_WORD = re.compile(rf"{_LETTER}+(?:[-']{_LETTER}+)*")


def words(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFC", text))


def diacritic_share(text: str) -> float | None:
    """Share of words carrying a tone mark or under-dot. Natural Yoruba text is
    typically well above 40%; near 0% means tone marks were dropped."""
    ws = words(text)
    return sum(has_marks(w) for w in ws) / len(ws) if ws else None


def english_leakage(source: str, output: str) -> float | None:
    """Share of output words copied untranslated from the English (names excluded)."""
    src = {w.lower() for w in words(source) if len(w) >= 4 and w[0].islower() and w.isascii()}
    out = [w.lower() for w in words(output)]
    return sum(w in src for w in out) / len(out) if out else None


def is_looping(output: str) -> bool:
    """Repeating output: a 3-word sequence 3+ times, or one piece 4+ times in a row
    (hyphens count as breaks, so "dín-dín-dín-dín" is caught)."""
    toks = [t for t in re.split(r"[\s-]+", output.lower()) if t]
    grams = Counter(tuple(toks[i:i + 3]) for i in range(len(toks) - 2))
    if any(c >= 3 for c in grams.values()):
        return True
    run = 1
    for a, b in zip(toks, toks[1:]):
        run = run + 1 if a == b else 1
        if run >= 4:
            return True
    return False


def glossary_check(source: str, output: str, glossary: list[tuple[str, str]]) -> list[dict]:
    """For each glossary term in the English, is the agreed Yoruba term in the output?"""
    results = []
    out_l = output.lower()
    out_plain = strip_marks(output).lower()
    taken: list[tuple[int, int]] = []
    for en, yo in sorted(glossary, key=lambda g: -len(g[0])):  # "Holy Spirit" before "Spirit"
        for m in re.finditer(rf"\b{re.escape(en)}\b", source, re.IGNORECASE):
            if any(a < m.end() and m.start() < b for a, b in taken):
                continue
            taken.append((m.start(), m.end()))
            exact = yo.lower() in out_l
            results.append({"en": en, "yo": yo, "exact": exact,
                            "without_tones": exact or strip_marks(yo).lower() in out_plain})
            break
    return results


def apply_corrections(text: str, corrections: list[tuple[str, str]]) -> tuple[str, list[str]]:
    """Replace confirmed wrong words/phrases (whole words, case kept for the first letter)."""
    fixed = []
    for wrong, right in corrections:
        pat = re.compile(rf"(?<!{_LETTER}){re.escape(wrong)}(?!{_LETTER})", re.IGNORECASE)

        def sub(m, right=right):
            fixed.append(f"{m.group(0)} → {right}")
            return right[0].upper() + right[1:] if m.group(0)[0].isupper() else right

        text = pat.sub(sub, unicodedata.normalize("NFC", text))
    return text, fixed


def measure(source: str, output: str, glossary) -> dict:
    g = glossary_check(source, output, glossary)
    n_src = len(source.split())
    return {
        "empty": not output.strip(),
        "copied": strip_marks(output).strip().lower() == source.strip().lower(),
        "looping": is_looping(output),
        "diacritic_share": diacritic_share(output),
        "english_leakage": english_leakage(source, output),
        "word_ratio": len(output.split()) / n_src if n_src else None,
        "char_ratio": len(output) / len(source) if source else None,
        "glossary_terms": len(g),
        "glossary_exact": sum(x["exact"] for x in g),
        "glossary_without_tones": sum(x["without_tones"] for x in g),
    }


# ------------------------------------------------------------------ model backends


class Translator:
    def __init__(self, key: str, glossary, examples, device: str):
        import torch

        self.torch = torch
        self.cfg = MODELS[key]
        self.kind = self.cfg["kind"]
        self.glossary, self.examples = glossary, examples
        self.device = device
        repo = self.cfg["repo"]
        dtype = torch.bfloat16 if device == "cpu" else torch.float16
        from transformers import AutoTokenizer

        if self.kind == "gguf":
            from huggingface_hub import hf_hub_download
            from llama_cpp import Llama

            path = hf_hub_download(repo, self.cfg["file"])
            self.model = Llama(model_path=path, n_ctx=4096, n_threads=os.cpu_count() or 4,
                               n_gpu_layers=-1 if device == "cuda" else 0, verbose=False)
            return
        if self.kind == "causal":
            from transformers import AutoModelForCausalLM
            self.tok = AutoTokenizer.from_pretrained(repo)
            self.model = AutoModelForCausalLM.from_pretrained(repo, dtype=dtype)
        else:
            from transformers import AutoModelForSeq2SeqLM
            kwargs = {"src_lang": "eng_Latn"} if self.kind == "nllb" else (
                {"src_lang": "en"} if self.kind == "m2m" else {})
            self.tok = AutoTokenizer.from_pretrained(repo, **kwargs)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(repo, dtype=dtype)
        self.model.to(device).eval()

    def _seq2seq(self, batch: list[str]) -> list[str]:
        gen = {"max_new_tokens": 256, "max_length": None, "num_beams": 4}
        if self.kind == "nllb":
            gen["forced_bos_token_id"] = self.tok.convert_tokens_to_ids("yor_Latn")
        elif self.kind == "m2m":
            gen["forced_bos_token_id"] = self.tok.get_lang_id("yo")
        elif self.kind == "madlad":
            batch = [f"<2yo> {s}" for s in batch]
        enc = self.tok(batch, return_tensors="pt", padding=True).to(self.device)
        with self.torch.inference_mode():
            out = self.model.generate(**enc, **gen)
        return [unicodedata.normalize("NFC", t.strip())
                for t in self.tok.batch_decode(out, skip_special_tokens=True)]

    def prompt(self, sentence: str) -> str:
        """Few-shot prompt for a base (not chat) model, with relevant glossary terms."""
        lines = ["Translate English sermon sentences into Yoruba. Use full Yoruba tone marks "
                 "and under-dots, and reverent church language."]
        terms = [(en, yo) for en, yo in self.glossary
                 if re.search(rf"\b{re.escape(en)}\b", sentence, re.IGNORECASE)]
        if terms:
            lines.append("Required terms: " + "; ".join(f"{en} = {yo}" for en, yo in terms) + ".")
        lines.append("")
        # Examples with number placeholders (#1#) only when the sentence has one.
        has_slot = bool(re.search(r"#\d+#", sentence))
        for en, yo in self.examples:
            if re.search(r"#\d+#", en) and not has_slot:
                continue
            lines += [f"English: {en}", f"Yoruba: {yo}", ""]
        lines += [f"English: {sentence}", "Yoruba:"]
        return "\n".join(lines)

    def _causal(self, sentence: str) -> str:
        enc = self.tok(self.prompt(sentence), return_tensors="pt").to(self.device)
        n_in = enc["input_ids"].shape[1]
        with self.torch.inference_mode():
            out = self.model.generate(
                **enc, max_new_tokens=min(256, 12 + 4 * len(sentence.split())),
                do_sample=False, stop_strings=["\n"], tokenizer=self.tok,
                pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id,
            )
        text = self.tok.decode(out[0, n_in:], skip_special_tokens=True)
        return unicodedata.normalize("NFC", text.split("\n")[0].strip())

    def _gguf(self, sentence: str) -> str:
        out = self.model(self.prompt(sentence), max_tokens=min(256, 12 + 4 * len(sentence.split())),
                         temperature=0.0, stop=["\n"])
        return unicodedata.normalize("NFC", out["choices"][0]["text"].strip())

    def translate(self, sentences: list[str], batch_size: int = 8) -> tuple[list[str], list[float]]:
        outputs, secs = [], []
        if self.kind in ("causal", "gguf"):
            step = self._gguf if self.kind == "gguf" else self._causal
            for i, s in enumerate(sentences, 1):
                t = time.time()
                outputs.append(step(s))
                secs.append(time.time() - t)
                if i % 5 == 0:
                    print(f"      {i}/{len(sentences)}", file=sys.stderr)
        else:
            for b in range(0, len(sentences), batch_size):
                batch = sentences[b:b + batch_size]
                t = time.time()
                outputs += self._seq2seq(batch)
                secs += [(time.time() - t) / len(batch)] * len(batch)
        return outputs, secs

    def close(self):
        del self.model
        gc.collect()


# ------------------------------------------------------------------ run / report


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _pct(x):
    return "n/a" if x is None else f"{x * 100:.0f}%"


def write_outputs(out: Path, sentences, results, metrics, glossary, seed):
    models = list(results)
    with open(out / "translations.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "english"] + models)
        for i, s in enumerate(sentences):
            w.writerow([i + 1, s] + [results[m]["outputs"][i] for m in models])

    # Blind rating sheet: every (sentence, model) pair, shuffled, model hidden.
    items = [(i, m) for i in range(len(sentences)) for m in models]
    random.Random(seed).shuffle(items)
    with open(out / "rating_sheet.csv", "w", newline="", encoding="utf-8") as fh, \
         open(out / "rating_key.csv", "w", newline="", encoding="utf-8") as kh:
        sheet, key = csv.writer(fh), csv.writer(kh)
        sheet.writerow(["item", "english", "yoruba",
                        "rating (3 = correct and natural, 2 = understandable but awkward, "
                        "1 = wrong or misleading)",
                        "tone_marks_ok (y/n)", "notes"])
        key.writerow(["item", "sentence_id", "model"])
        for n, (i, m) in enumerate(items, 1):
            sheet.writerow([n, sentences[i], results[m]["outputs"][i], "", "", ""])
            key.writerow([n, i + 1, m])

    lines = [
        "# English → Yoruba translation comparison",
        "",
        f"{len(sentences)} sentences · {len(models)} models · device: CPU/GPU as run. "
        "Automatic measurements only; **native-speaker ratings decide** (see below).",
        "",
        "| Model | Licence | Size | Sec/sentence | Tone-marked words | Glossary terms used (exact / ignoring tones) | English left in | Words vs English | Failures |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for m in models:
        ms = metrics[m]
        cfg = MODELS[m]
        g_terms = sum(x["glossary_terms"] for x in ms)
        g_exact = sum(x["glossary_exact"] for x in ms)
        g_plain = sum(x["glossary_without_tones"] for x in ms)
        fails = sum(x["empty"] or x["copied"] or x["looping"] for x in ms)
        g_text = (f"{_pct(g_exact / g_terms)} / {_pct(g_plain / g_terms)}" if g_terms else "n/a")
        lines.append(
            f"| {m} | {cfg['licence']} | {cfg['size']} | {_mean(results[m]['secs']):.2f} | "
            f"{_pct(_mean([x['diacritic_share'] for x in ms]))} | {g_text} | "
            f"{_pct(_mean([x['english_leakage'] for x in ms]))} | "
            f"{_mean([x['word_ratio'] for x in ms]):.2f}× | {fails} |"
        )
    lines += [
        "",
        "**How to read this**",
        "",
        "- **Tone-marked words:** share of output words with a tone mark or under-dot. "
        "Near 0% means tones were dropped, which the Yoruba voice can't recover from.",
        "- **Glossary terms used:** when the English contained a glossary term, how often the "
        "agreed Yoruba term appeared. Only the prompted model (AfriqueGemma) is told the "
        "glossary; the others show how often they happen to match.",
        "- **English left in:** share of output words copied from the English source "
        "(names excluded). High values mean untranslated text.",
        "- **Words vs English:** Yoruba words per English word: a first estimate of how much "
        "longer the Yoruba speech will be (the real duration ratio comes from the voice stage).",
        "- **Failures:** empty output, English copied back, or repeating loops.",
        "",
        "## Next: native-speaker ratings",
        "",
        "1. Give `rating_sheet.csv` to 3–5 fluent Yoruba speakers. Model names are hidden.",
        "2. They fill in the rating (1–3), tone marks (y/n) and any notes.",
        "3. Run `python translation/compare.py score <this folder> <filled sheet>.csv` "
        "(one sheet per rater, or several sheets at once).",
        "",
        "Keep `rating_key.csv` away from raters.",
        "",
        "## Side by side (first 10 sentences)",
        "",
    ]
    for i, s in enumerate(sentences[:10]):
        lines.append(f"**{i + 1}. {s}**")
        lines.append("")
        for m in models:
            lines.append(f"- *{m}:* {results[m]['outputs'][i]}")
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def cmd_run(args) -> int:
    sentences = load_sentences(args.input, args.limit, args.seed)
    if not sentences:
        print(f"No usable sentences in {args.input}", file=sys.stderr)
        return 1
    glossary = read_tsv(args.glossary) if args.glossary.exists() else []
    examples = read_tsv(args.examples) if args.examples.exists() else []
    args.output.mkdir(parents=True, exist_ok=True)

    import torch
    torch.set_num_threads(os.cpu_count() or 4)
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{len(sentences)} sentences; device {device}", file=sys.stderr)

    results, metrics = {}, {}
    for key in args.models:
        cache = args.output / f"cache_{key}.tsv"
        if cache.exists() and not args.force:
            rows = [r.split("\t") for r in cache.read_text(encoding="utf-8").splitlines()]
            cached = {r[0]: (r[1], float(r[2])) for r in rows if len(r) == 3}
            if all(s in cached for s in sentences):
                print(f"== {key}: cached", file=sys.stderr)
                outs = [cached[s][0] for s in sentences]
                secs = [cached[s][1] for s in sentences]
                results[key] = {"outputs": outs, "secs": secs}
                metrics[key] = [measure(s, o, glossary) for s, o in zip(sentences, outs)]
                continue
        print(f"== {key} ({MODELS[key]['repo']}, {MODELS[key]['licence']})", file=sys.stderr)
        try:
            t0 = time.time()
            tr = Translator(key, glossary, examples, device)
            print(f"   loaded in {time.time() - t0:.0f}s; translating…", file=sys.stderr)
            outs, secs = tr.translate(sentences)
            tr.close()
        except Exception as exc:
            print(f"   FAILED: {exc}", file=sys.stderr)
            continue
        cache.write_text("\n".join(f"{s}\t{o}\t{t:.3f}" for s, o, t in
                                   zip(sentences, (o.replace("\t", " ") for o in outs), secs)),
                         encoding="utf-8")
        results[key] = {"outputs": outs, "secs": secs}
        metrics[key] = [measure(s, o, glossary) for s, o in zip(sentences, outs)]
        print(f"   {_mean(secs):.2f}s per sentence", file=sys.stderr)

    if not results:
        return 2
    write_outputs(args.output, sentences, results, metrics, glossary, args.seed)
    print(f"\nSummary: {args.output / 'summary.md'}", file=sys.stderr)
    return 0


def cmd_score(args) -> int:
    key = {}
    with open(args.folder / "rating_key.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key[row["item"]] = row["model"]
    ratings: dict[str, list[int]] = defaultdict(list)
    tones: dict[str, list[bool]] = defaultdict(list)
    for sheet in args.sheets:
        with open(sheet, encoding="utf-8-sig") as fh:
            reader = csv.reader(fh)
            next(reader)
            for row in reader:
                if len(row) < 4 or row[0] not in key:
                    continue
                model = key[row[0]]
                if row[3].strip() in {"1", "2", "3"}:
                    ratings[model].append(int(row[3]))
                if len(row) > 4 and row[4].strip().lower()[:1] in {"y", "n"}:
                    tones[model].append(row[4].strip().lower().startswith("y"))
    if not ratings:
        print("No ratings found in the sheet(s).", file=sys.stderr)
        return 1
    print("| Model | Ratings | Average (1–3) | Correct and natural | Wrong or misleading | Tone marks OK |")
    print("|---|---|---|---|---|---|")
    for model, rs in sorted(ratings.items(), key=lambda kv: -_mean(kv[1])):
        t = tones.get(model)
        print(f"| {model} | {len(rs)} | {_mean(rs):.2f} | {_pct(rs.count(3) / len(rs))} | "
              f"{_pct(rs.count(1) / len(rs))} | {_pct(sum(t) / len(t)) if t else 'n/a'} |")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="translate with each model and measure")
    r.add_argument("-o", "--output", type=Path, required=True)
    r.add_argument("--input", type=Path, default=HERE / "test_sentences_en.txt",
                   help="sentence file, or an analysis output folder")
    r.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=list(MODELS))
    r.add_argument("--limit", type=int, default=60, help="max sentences (random sample)")
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--glossary", type=Path, default=HERE / "glossary.tsv")
    r.add_argument("--examples", type=Path, default=HERE / "examples.tsv")
    r.add_argument("--device", default="auto", help="cpu, cuda or auto")
    r.add_argument("--force", action="store_true", help="ignore cached translations")
    s = sub.add_parser("score", help="summarise native-speaker ratings")
    s.add_argument("folder", type=Path)
    s.add_argument("sheets", type=Path, nargs="+")
    args = ap.parse_args()
    return cmd_run(args) if args.cmd == "run" else cmd_score(args)


if __name__ == "__main__":
    sys.exit(main())
