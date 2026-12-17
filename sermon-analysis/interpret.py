#!/usr/bin/env python3
"""Interpret an English recording into Yoruba speech and captions (offline prototype).

    python interpret.py my_recording.m4a -o interpretations/
    python interpret.py my_recording.m4a -o interpretations/ --translator afrinllb

Stages: speech recognition (Whisper) → sentences (with forced split of long ones) →
English→Yoruba translation (AfriqueGemma-12B by default) → tone-mark and glossary checks →
Yoruba voice (MMS-TTS) → a simulation of what a live listener would hear and when.

Outputs in <output>/<recording name>/:
  yoruba_only.wav          all Yoruba sentences back to back
  live_simulation.wav      the original English quietly underneath, Yoruba where a live
                           listener would hear it (realistic delays and backlog)
  yoruba_earpiece.wav      Yoruba only, at live timings: what an earpiece listener hears
  yoruba.srt, english.srt  captions (Yoruba at live timings)
  report.md                every sentence side by side, checks, delays, speech-length ratio
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from sermon_analysis import audio as audio_mod
from sermon_analysis import number_slots, pipeline, transcribe
from sermon_analysis.voice import write_wav


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", type=Path)
    ap.add_argument("-o", "--output", type=Path, default=Path("interpretations"))
    ap.add_argument("--translator", default="afriquegemma-12b-q4",
                    help="translation model key from translation/compare.py "
                         "(afriquegemma-12b-q4, afrinllb, nllb-1.3b, …)")
    ap.add_argument("--asr-model", default="small", help="Whisper model (small, medium, …)")
    ap.add_argument("--prompt", default=None, help="names/terms to hint to the recogniser")
    ap.add_argument("--max-words", type=int, default=25,
                    help="split sentences longer than this (default 25)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--glossary", type=Path,
                    default=Path(__file__).parent / "translation" / "glossary.tsv")
    ap.add_argument("--corrections", type=Path,
                    default=Path(__file__).parent / "translation" / "corrections.tsv",
                    help="confirmed wrong → right Yoruba fixes applied after translation")
    ap.add_argument("--numbers", type=Path, default=number_slots.TABLE,
                    help="reviewed Yoruba numbers table (translation/yoruba_numbers_review.csv)")
    ap.add_argument("--examples", type=Path,
                    default=Path(__file__).parent / "translation" / "examples.tsv")
    ap.add_argument("--pause", default="auto",
                    help="pause (seconds) that ends a sentence: 'auto' measures it from the "
                         "recording, 'off' uses punctuation only (default auto)")
    for k, v in pipeline.DEFAULT_LATENCY.items():
        ap.add_argument(f"--latency-{k.replace('_', '-')}", type=float,
                        default=None if k == "end_of_sentence_wait" else v,
                        help=f"assumed live {k.replace('_', ' ')} time in seconds (default {v}"
                             + ("; with --pause, the measured pause" if k == "end_of_sentence_wait" else "")
                             + ")")
    ap.add_argument("--english-volume", type=float, default=0.25,
                    help="volume of the English under the Yoruba in live_simulation.wav")
    args = ap.parse_args()

    out = args.output / args.recording.stem
    out.mkdir(parents=True, exist_ok=True)
    log = lambda msg: print(msg, file=sys.stderr)  # noqa: E731

    # 1. Audio and recognition (cached).
    samples = audio_mod.load(str(args.recording))
    duration = len(samples) / audio_mod.SAMPLE_RATE
    log(f"{args.recording.name}: {duration / 60:.1f} min")
    cache = out / "transcript.json"
    cached = json.loads(cache.read_text()) if cache.exists() else None
    if cached and cached.get("model") == args.asr_model:
        segments = cached["segments"]
        log("  using cached transcript")
    else:
        log(f"  recognising speech (Whisper {args.asr_model})…")
        model = transcribe.load_model(args.asr_model, args.device, "int8")
        segments = transcribe.transcribe(model, samples, "en", args.prompt)
        cache.write_text(json.dumps({"model": args.asr_model, "segments": segments}))
        del model

    # 2. Sentences: punctuation, plus this speaker's sentence-end pause.
    end_gaps = []
    if args.pause == "auto":
        pause, end_gaps = pipeline.sentence_end_pause(segments)
    else:
        pause = None if args.pause == "off" else float(args.pause)
    if args.latency_end_of_sentence_wait is None:
        args.latency_end_of_sentence_wait = (
            pause if pause is not None else pipeline.DEFAULT_LATENCY["end_of_sentence_wait"])
    if pause is not None:
        log(f"  sentence-end pause: {pause:.2f} s" + (
            f" (measured from {len(end_gaps)} sentence ends)" if end_gaps else ""))
    sents = [{"words": ws, "english": pipeline.text_of(ws), "en_start": ws[0]["start"],
              "en_end": ws[-1]["end"]} for ws in pipeline.segment(segments, args.max_words, pause)]
    if not sents:
        log("No speech recognised.")
        return 1
    log(f"  {len(sents)} sentences")
    # Numbers with reviewed Yoruba words become placeholders the translator copies through;
    # other numbers become English words (the voice can't read digits).
    table = number_slots.load_table(args.numbers) if args.numbers.exists() else {}
    for s in sents:
        s["plan"] = number_slots.protect(s["english"], table)

    # 3. Translation (cached per translator and input).
    compare = pipeline.load_compare()
    glossary = compare.read_tsv(args.glossary) if args.glossary.exists() else []
    examples = compare.read_tsv(args.examples) if args.examples.exists() else []
    # The cache name includes the glossary and examples, so editing them re-translates.
    import hashlib
    prompt_key = hashlib.sha1(json.dumps([glossary, examples], ensure_ascii=False).encode()).hexdigest()[:8]
    tcache = out / f"translations_{args.translator}_{prompt_key}.json"
    done = json.loads(tcache.read_text()) if tcache.exists() else {}
    state = {"tr": None}

    def translate(texts: list[str]) -> None:
        todo = list(dict.fromkeys(t for t in texts if t not in done))
        if not todo:
            return
        if state["tr"] is None:
            import torch
            torch.set_num_threads(__import__("os").cpu_count() or 4)
            device = args.device if args.device != "auto" else (
                "cuda" if torch.cuda.is_available() else "cpu")
            log(f"  loading {args.translator} on {device}…")
            state["tr"] = compare.Translator(args.translator, glossary, examples, device)
        log(f"  translating {len(todo)} sentences…")
        outs, secs = state["tr"].translate(todo)
        for en, yo, t in zip(todo, outs, secs):
            done[en] = {"yoruba": yo, "seconds_here": t}
        tcache.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")

    first = number_slots.style_for(compare.MODELS[args.translator]["kind"])
    pending = list(sents)
    for style in (first, number_slots.other_style(first), None):
        for s in pending:
            s["mt_input"] = s["plan"].render(style if s["plan"].slots else None)
        translate([s["mt_input"] for s in pending])
        left = []
        for s in pending:
            filled = number_slots.fill(s["plan"], done[s["mt_input"]]["yoruba"], style)
            if filled is None:
                left.append(s)
                continue
            s["number_style"] = style if s["plan"].slots else None
            s["yoruba"], s["translate_seconds_here"] = filled, done[s["mt_input"]]["seconds_here"]
        if left:
            log(f"    {len(left)} sentences lost a number placeholder ({style}); trying again")
        pending = left
    # Spelled-out numbers can send a translator into a loop: retry those with the digits.
    loops = [s for s in sents if s["number_style"] is None and s["mt_input"] != s["english"]
             and compare.is_looping(s["yoruba"])]
    if loops:
        translate([s["english"] for s in loops])
        for s in loops:
            log(f"    looping output; using the digits version: {s['english'][:60]}")
            s["mt_input"] = s["english"]
            s["yoruba"] = done[s["english"]]["yoruba"]
    if state["tr"] is not None:
        state["tr"].close()
    corrections = compare.read_tsv(args.corrections) if args.corrections.exists() else []
    for s in sents:
        s["yoruba"], s["corrected"] = compare.apply_corrections(s["yoruba"], corrections)
        s["checks"] = compare.measure(s["english"], s["yoruba"], glossary)
        s["glossary"] = compare.glossary_check(s["english"], s["yoruba"], glossary)
        s["untoned_words"] = pipeline.tone_mark_issues(s["yoruba"])

    # 4. Yoruba voice.
    log("  speaking Yoruba (MMS-TTS)…")
    voice = pipeline.YorubaVoice()
    clips = []
    for s in sents:
        clip, secs = pipeline.timed(voice.speak, s["yoruba"])
        clip = pipeline.resample(clip, voice.rate, audio_mod.SAMPLE_RATE)
        clips.append(clip)
        s["yo_duration"] = len(clip) / audio_mod.SAMPLE_RATE
        s["voice_seconds_here"] = secs
        s["en_duration"] = s["en_end"] - s["en_start"]

    # 5. Live timing simulation and audio outputs.
    latency = {k: getattr(args, f"latency_{k}") for k in pipeline.DEFAULT_LATENCY}
    pipeline.simulate_live(sents, latency)
    sr = audio_mod.SAMPLE_RATE

    back_to_back = []
    for clip in clips:
        back_to_back += [clip, np.zeros(int(0.4 * sr), dtype=np.float32)]
    write_wav(out / "yoruba_only.wav", np.concatenate(back_to_back), sr)

    earpiece = np.zeros(len(samples), dtype=np.float32)
    for s, clip in zip(sents, clips):
        earpiece = pipeline.place(earpiece, clip, s["play_start"], sr)
    write_wav(out / "yoruba_earpiece.wav", earpiece, sr)

    english = samples * (args.english_volume / (np.abs(samples).max() or 1.0))
    mix = pipeline.place(np.zeros(len(earpiece), dtype=np.float32), english, 0.0, sr)
    mix = pipeline.place(mix, earpiece, 0.0, sr)
    write_wav(out / "live_simulation.wav", mix / max(1.0, np.abs(mix).max()), sr)

    pipeline.write_srt(out / "yoruba.srt", [(s["play_start"], s["play_end"], s["yoruba"])
                                            for s in sents])
    pipeline.write_srt(out / "english.srt", [(s["en_start"], s["en_end"], s["english"])
                                             for s in sents])

    # 6. Report.
    en_total = sum(s["en_duration"] for s in sents)
    yo_total = sum(s["yo_duration"] for s in sents)
    ratio = yo_total / en_total if en_total else None
    lags = [s["lag_after_sentence_end"] for s in sents]
    waited = sum(1 for s in sents if s["waited_for_previous"] > 0.05)
    g_terms = sum(len(s["glossary"]) for s in sents)
    g_ok = sum(x["exact"] for s in sents for x in s["glossary"])
    t_mean = np.mean([s["translate_seconds_here"] for s in sents])

    lines = [
        f"# Interpretation: {args.recording.name}",
        "",
        f"English {duration:.0f} s · {len(sents)} sentences · recogniser Whisper `{args.asr_model}` · "
        f"translator `{args.translator}` · Yoruba voice `{voice.name}`",
        "",
        "## Listen",
        "",
        "- `live_simulation.wav`: the English quietly underneath, with the Yoruba where a live "
        "listener would hear it",
        "- `yoruba_earpiece.wav`: Yoruba only, at live timings",
        "- `yoruba_only.wav`: all Yoruba sentences back to back",
        "- `yoruba.srt` / `english.srt`: captions",
        "",
        "## Key numbers",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Yoruba speech ÷ English speech | **{ratio:.2f}×** ({yo_total:.0f} s vs {en_total:.0f} s) |"
        if ratio else "| Yoruba speech ÷ English speech | n/a |",
        f"| Delay after each English sentence ends (median / max) | "
        f"{np.median(lags):.1f} s / {max(lags):.1f} s |",
        f"| Sentences that had to wait for the previous Yoruba one | {waited} of {len(sents)} |",
        f"| Glossary terms used as agreed | {g_ok} of {g_terms} |" if g_terms
        else "| Glossary terms used as agreed | none in this recording |",
        f"| Sentences with words missing tone marks | "
        f"{sum(1 for s in sents if s['untoned_words'])} of {len(sents)} |",
        f"| Sentences with numbers left as digits (not spoken) | "
        f"{sum(1 for s in sents if any(c.isdigit() for c in s['yoruba']))} of {len(sents)} |",
        f"| Numbers spoken from the reviewed table | "
        f"{sum(len(s['plan'].slots) for s in sents if s['number_style'])} of "
        f"{sum(len(s['plan'].slots) for s in sents)} |",
        f"| Numbers not in the table (spelled out in English first) | "
        f"{sum(len(s['plan'].unreviewed) for s in sents)} |",
        f"| Translation time on this machine | {t_mean:.1f} s per sentence |",
        "",
        pipeline.speech_rate_note(ratio),
        "",
        (f"Sentences end at punctuation or at a pause of **{pause:.2f} s** or more"
         + (f", measured from this speaker's {len(end_gaps)} punctuated sentence ends "
            f"(pauses {', '.join(f'{g:.2f}' for g in sorted(end_gaps)[:8])}"
            f"{'…' if len(end_gaps) > 8 else ''} s)" if end_gaps else "")
         + (". Few sentence ends: record a few minutes for a reliable value." if 0 < len(end_gaps) < 20 else ".")
         if pause is not None else "Sentences end at punctuation only (--pause off)."),
        "",
        "Live timings assume target hardware (a GPU PC): "
        + ", ".join(f"{k.replace('_', ' ')} {v:.1f} s" for k, v in latency.items())
        + f" = {sum(latency.values()):.1f} s after each sentence ends. "
        "Change them with the `--latency-…` options.",
        "",
        "## Sentence by sentence",
        "",
    ]
    for n, s in enumerate(sents, 1):
        flags = []
        missed = [x["en"] for x in s["glossary"] if not x["exact"]]
        if missed:
            flags.append("glossary term not used: " + ", ".join(missed))
        if s["corrected"]:
            flags.append("corrected from the corrections list: " + ", ".join(s["corrected"]))
        if s["untoned_words"]:
            flags.append("no tone marks: " + ", ".join(s["untoned_words"]))
        plan = s["plan"]
        if plan.slots and s["number_style"] is None:
            flags.append("translator dropped a number placeholder; numbers were translated "
                         "from English words, check them: " + ", ".join(x["english"] for x in plan.slots))
        if plan.unreviewed:
            flags.append("number not in the reviewed table, check it: " + ", ".join(plan.unreviewed))
        if s["checks"]["looping"]:
            flags.append("translation repeats itself")
        digits = __import__("re").findall(r"\d+", s["yoruba"])
        if digits:
            flags.append("numbers left as digits (the voice skips them): " + ", ".join(digits))
        if s["checks"]["english_leakage"]:
            flags.append(f"English left in: {s['checks']['english_leakage'] * 100:.0f}% of words")
        if s["waited_for_previous"] > 0.05:
            flags.append(f"waited {s['waited_for_previous']:.1f} s for the previous sentence")
        lines += [
            f"**{n}.** *{s['en_start']:.1f}–{s['en_end']:.1f} s (Yoruba plays at "
            f"{s['play_start']:.1f} s, {s['lag_after_sentence_end']:.1f} s after the English "
            f"sentence ends)*",
            "",
            f"- EN: {s['english']}",
            *([f"- Sent to translator: {s['mt_input']}"]
              if s["mt_input"] != s["english"] else []),
            *([f"- Reviewed numbers inserted: " + "; ".join(
                f"{x['english']} → {x['yoruba']}" for x in s["plan"].slots)]
              if s["number_style"] else []),
            f"- YO: {s['yoruba']}",
            f"- Length: English {s['en_duration']:.1f} s → Yoruba {s['yo_duration']:.1f} s",
        ]
        if flags:
            lines.append("- ⚠ " + "; ".join(flags))
        lines.append("")
    lines += [
        "## Not yet in this prototype",
        "",
        "- Scripture insertion from a Yoruba Bible (references are translated, not looked up).",
        "- The preacher's or a translator's own voice (this uses the standard MMS Yoruba voice).",
        "- Yoruba/Pidgin pass-through for code-switching (everything is treated as English).",
        "",
        "Licences: Whisper (MIT); AfriqueGemma (CC BY 4.0 + Gemma terms) or AfriNLLB "
        "(CC BY-NC 4.0); MMS-TTS Yoruba voice (CC BY-NC 4.0).",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "sentences.json").write_text(json.dumps(
        [{**{k: v for k, v in s.items() if k not in ("words", "plan")},
          "numbers": s["plan"].slots, "numbers_not_in_table": s["plan"].unreviewed}
         for s in sents],
        ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log(f"  done: {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    t0 = time.time()
    code = main()
    print(f"  total {time.time() - t0:.0f} s", file=sys.stderr)
    sys.exit(code)
