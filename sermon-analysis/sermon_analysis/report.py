"""Charts, per-recording reports, and the cross-recording summary."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import speech as speech_mod  # noqa: E402

INK = "#1f2933"
ACCENT = "#2f6fb2"
MUTED = "#9aa5b1"
WARN = "#c2410c"


def _fmt(x, spec=".0f", unit=""):
    return "n/a" if x is None else f"{x:{spec}}{unit}"


def _pct(x):
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e4e7eb", linewidth=0.8)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- charts


def charts(m: dict, speech_regions, lang_windows, out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    a, s = m["audio"], m["delivery"]

    # Loudness over time, with speech regions shaded.
    loud = a["loudness_per_sec_dbfs"]
    if loud:
        fig, ax = plt.subplots(figsize=(10, 3))
        t = np.arange(len(loud)) / 60
        for start, end in speech_regions:
            ax.axvspan(start / 60, end / 60, color="#dbe7f3", linewidth=0)
        ax.plot(t, loud, color=ACCENT, linewidth=0.8)
        if a.get("speech_level_dbfs") is not None:
            ax.axhline(a["speech_level_dbfs"], color=INK, linestyle="--", linewidth=0.8)
        _style(ax, "Loudness (shaded = speech detected; dashed = typical speech level)",
               "minutes", "dBFS")
        ax.set_ylim(max(-80, min(loud) - 3), 0)
        fig.tight_layout()
        fig.savefig(out_dir / "loudness.png", dpi=120)
        plt.close(fig)
        made.append("loudness.png")

    if "rate" not in s:
        return made

    # Words per minute, minute by minute.
    wpm = s["rate"]["wpm_per_minute"]
    if wpm:
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.bar(np.arange(len(wpm)) + 0.5, wpm, width=0.85, color=ACCENT)
        ax.axhline(s["rate"]["wpm_overall"], color=INK, linestyle="--", linewidth=0.8)
        _style(ax, "Speaking rate per minute (dashed = whole-sermon average)",
               "minute", "words per minute")
        fig.tight_layout()
        fig.savefig(out_dir / "speaking_rate.png", dpi=120)
        plt.close(fig)
        made.append("speaking_rate.png")

    # Pause lengths, split by whether the pause ends a sentence.
    gaps = s["_raw"]["gaps"]
    pauses_end = [g for g, b in gaps if b and g >= speech_mod.PAUSE_MIN_SEC]
    pauses_mid = [g for g, b in gaps if not b and g >= speech_mod.PAUSE_MIN_SEC]
    if pauses_end or pauses_mid:
        fig, ax = plt.subplots(figsize=(8, 3.2))
        bins = np.arange(0.15, 3.05, 0.1)
        ax.hist([np.clip(pauses_mid, 0, 3), np.clip(pauses_end, 0, 3)], bins=bins,
                stacked=True, color=[MUTED, ACCENT], label=["mid-sentence", "after sentence end"])
        best = s["sentence_boundaries"]["best"]
        if best:
            ax.axvline(best["threshold_ms"] / 1000, color=WARN, linestyle="--", linewidth=1)
        ax.legend(frameon=False)
        _style(ax, "Pause lengths (dashed = suggested end-of-sentence threshold; 3s+ grouped)",
               "seconds", "pauses")
        fig.tight_layout()
        fig.savefig(out_dir / "pauses.png", dpi=120)
        plt.close(fig)
        made.append("pauses.png")

    # Sentence length.
    sw = s["_raw"]["sentence_words"]
    if sw:
        fig, ax = plt.subplots(figsize=(8, 3.2))
        ax.hist(np.clip(sw, 0, 60), bins=np.arange(0, 62, 2), color=ACCENT)
        _style(ax, "Sentence length (60+ grouped)", "words per sentence", "sentences")
        fig.tight_layout()
        fig.savefig(out_dir / "sentence_length.png", dpi=120)
        plt.close(fig)
        made.append("sentence_length.png")

    # Language timeline.
    if lang_windows:
        fig, ax = plt.subplots(figsize=(10, 1.6))
        expected = m["content"]["language_mixing"].get("expected_language", "en")
        for w in lang_windows:
            color = ACCENT if w["language"] == expected else WARN
            if w["prob"] < 0.5:
                color = MUTED
            ax.axvspan(w["start"] / 60, w["end"] / 60, color=color, linewidth=0)
        ax.set_yticks([])
        _style(ax, f"Spoken language (blue = {expected}, orange = other, grey = unsure)",
               "minutes", "")
        ax.grid(False)
        fig.tight_layout()
        fig.savefig(out_dir / "language.png", dpi=120)
        plt.close(fig)
        made.append("language.png")

    return made


# ---------------------------------------------------------------- implications


def implications(m: dict) -> list[str]:
    """Turn measurements into concrete settings and warnings for the live pipeline."""
    out = []
    a, s, c = m["audio"], m["delivery"], m["content"]

    if "rate" in s:
        best = s["sentence_boundaries"]["best"]
        sent = s["sentences"]["duration_sec"]
        if best:
            out.append(
                f"**Segmentation:** a pause of about **{best['threshold_ms']} ms** best marks a "
                f"sentence end for this preacher ({_pct(best['precision'])} of such pauses are "
                f"sentence ends; they catch {_pct(best['recall'])} of all sentence ends). The "
                "rest need punctuation- or meaning-based end detection, not pauses alone."
            )
        if sent["p50"] is not None:
            wait = sent["p50"] + (best["threshold_ms"] / 1000 if best else 0.5)
            out.append(
                f"**Built-in delay:** a typical sentence lasts {sent['p50']:.1f}s "
                f"(90% under {sent['p90']:.1f}s). Translation can't start until a sentence "
                f"ends, so the first Yoruba word of a typical sentence arrives at least "
                f"~{wait:.1f}s after its first English word, before any processing time."
            )
        if s["sentences"]["share_over_25_words"] > 0.1 or (sent["p90"] or 0) > 12:
            out.append(
                f"**Long sentences:** {_pct(s['sentences']['share_over_25_words'])} of sentences "
                "exceed 25 words. Add a forced split (e.g. at a clause break after ~12 s or "
                "~25 words) so listeners aren't left waiting in silence."
            )
        busiest = s["rate"]["wpm_busiest_minute"]
        burst = s["rate"]["wpm_15s_bursts"]["p95"]
        out.append(
            f"**Throughput:** {s['rate']['wpm_overall']:.0f} wpm on average, "
            f"{_fmt(busiest)} in the busiest minute and ~{_fmt(burst)} in fast 15-second "
            "bursts. The Yoruba voice must keep pace with the busiest minute *after* "
            "allowing for Yoruba being longer than English (ratio still to be measured)."
        )

    if a["clipping_fraction"] > 0.001:
        out.append(
            f"**Clipping:** {_pct(a['clipping_fraction'])} of samples are clipped (distorted). "
            "Lower the gain on the feed sent to the translator, or add a limiter before it."
        )
    if a["snr_db"] is not None and a["snr_db"] < 20:
        out.append(
            f"**Background:** the gaps between speech are only ~{a['snr_db']:.0f} dB quieter "
            "than the speech (congregation response, applause, music or room noise). Use a "
            "direct soundboard feed of the preacher's mic and/or noise suppression."
        )
    music = a["music_or_tone_in_pauses_fraction"]
    if music is not None and music > 0.2:
        out.append(
            f"**Music under the sermon?** Sustained tonal sound fills {_pct(music)} of the "
            "gaps between speech: likely instruments or singing, though crowd chanting can "
            "also trigger this. If it's music, send a speech-only mix (preacher's mic "
            "without instruments) to the translator."
        )
    if a["loud_burst_fraction"] and a["loud_burst_fraction"] > 0.05:
        out.append(
            f"**Shouting:** {_pct(a['loud_burst_fraction'])} of speech is 10 dB+ above the "
            "normal level. A compressor on the translator feed will keep recognition stable."
        )

    mix = c.get("language_mixing_sbpn") or c["language_mixing"]
    if mix.get("measured") and mix["other_language_share"] > 0.03:
        langs = ", ".join(f"{k} ({v:.0f}s)" for k, v in mix["other_languages_sec"].items())
        out.append(
            f"**Language mixing:** {_pct(mix['other_language_share'])} of speech is not "
            f"{mix['expected_language']} ({langs}). The pipeline should detect these "
            "stretches and pass Yoruba through untranslated (or translate Pidgin), instead "
            "of forcing English recognition on them."
        )

    if "recognition_confidence" in s:
        rc = s["recognition_confidence"]
        words = [w for w, _ in rc["most_frequent_low_confidence_words"][:12]]
        if words:
            out.append(
                f"**Vocabulary:** {_pct(rc['low_confidence_share'])} of words were recognised "
                f"with low confidence. Most frequent: {', '.join(words)}. Review these for the "
                "custom vocabulary and glossary."
            )

    v = m.get("voice", {})
    if v.get("measured"):
        mins = v["clean_speech_minutes"]
        out.append(
            f"**Preacher's voice:** median pitch {v['median_hz']:.0f} Hz, range "
            f"{v['range_semitones_p5_p95']:.0f} semitones. {len(v['reference_clips'])} clean "
            f"reference clips exported for voice cloning; {mins:.0f} min of clean speech in this "
            "recording overall (zero-shot cloning needs ~10–30 s; fine-tuning a voice needs "
            "roughly 30+ min, and benefits from several hours)."
        )

    sb = m.get("sbpn")
    if sb and sb.get("wer_vs_reference"):
        w = sb["wer_vs_reference"]
        better = "SBPN" if w["sbpn"] < w["whisper"] else "Whisper"
        out.append(
            f"**Recogniser choice:** against the reference transcript, Whisper's word error "
            f"rate is {_pct(w['whisper'])} and SBPN's is {_pct(w['sbpn'])}: **{better}** is "
            "more accurate on this preacher."
        )
    elif sb:
        out.append(
            f"**Recogniser choice:** Whisper and SBPN disagree on "
            f"{_pct(sb['whisper_vs_sbpn_disagreement'])} of words. Add a hand-corrected "
            "`.ref.txt` transcript to measure which is right; until then, listen to the "
            "'most different' passages in the SBPN section."
        )

    n_refs = len(c["scripture"])
    if n_refs:
        out.append(
            f"**Scripture:** {n_refs} Bible references detected. Look these verses up in the "
            "Yoruba Bible instead of translating the preacher's quotation."
        )
    return out


# ---------------------------------------------------------------- per-recording report


def recording_report(m: dict, chart_files: list[str]) -> str:
    a, s, c = m["audio"], m["delivery"], m["content"]
    f = m["file"]
    lines = [
        f"# Sermon analysis: {m['recording']}",
        "",
        f"Preacher: **{m['preacher']}** · Length: **{a['duration_sec'] / 60:.1f} min** · "
        f"Speech-recognition model: `{m['model']}`",
        "",
        "## What this means for the translation pipeline",
        "",
    ]
    lines += [f"- {x}" for x in implications(m)] or ["- Not enough speech to draw conclusions."]

    lines += [
        "",
        "## Audio quality",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| File format | {f['codec']}, {f['sample_rate']} Hz, {f['channels']} channel(s), "
        f"{_fmt((f['bit_rate'] or 0) / 1000, '.0f', ' kbps') if f['bit_rate'] else 'n/a'} |",
        f"| Speech detected | {_pct(a['speech_ratio'])} of the recording |",
        f"| Typical speech level | {_fmt(a['speech_level_dbfs'], '.1f', ' dBFS')} |",
        f"| Background level in gaps ≥1 s | {_fmt(a['background_level_dbfs'], '.1f', ' dBFS')} |",
        f"| Speech above background (SNR) | {_fmt(a['snr_db'], '.1f', ' dB')} |",
        f"| Peak | {_fmt(a['peak_dbfs'], '.1f', ' dBFS')} |",
        f"| Clipped samples | {_pct(a['clipping_fraction'])} |",
        f"| Loudness range in speech (p10–p95) | {_fmt(a['speech_loudness_range_db'], '.1f', ' dB')} |",
        f"| Speech 10 dB+ louder than usual | {_pct(a['loud_burst_fraction'])} |",
        f"| Gaps with sustained tones (music?) | {_pct(a['music_or_tone_in_pauses_fraction'])} |",
    ]

    if "rate" in s:
        r, p, se = s["rate"], s["pauses"], s["sentences"]
        lines += [
            "",
            "## Delivery",
            "",
            "| Measure | Value |",
            "|---|---|",
            f"| Words recognised | {s['word_count']:,} |",
            f"| Speaking rate, whole recording | {r['wpm_overall']:.0f} wpm |",
            f"| Speaking rate while speaking | {_fmt(r['wpm_while_speaking'])} wpm · "
            f"{_fmt(r['syllables_per_sec_while_speaking'], '.1f')} syllables/s |",
            f"| Busiest minute | {_fmt(r['wpm_busiest_minute'])} wpm |",
            f"| Fast 15-second bursts (p90 / p95) | {_fmt(r['wpm_15s_bursts']['p90'])} / "
            f"{_fmt(r['wpm_15s_bursts']['p95'])} wpm |",
            f"| Pauses (≥150 ms) | {p['count']:,} · {p['per_minute']:.1f} per minute |",
            f"| Pause length (median / p90 / max) | {_fmt(p['duration_sec']['p50'], '.2f')} / "
            f"{_fmt(p['duration_sec']['p90'], '.2f')} / {_fmt(p['duration_sec']['max'], '.1f')} s |",
            f"| Pause after a sentence end (median / p10) | "
            f"{_fmt(p['gap_after_sentence_end_sec']['p50'], '.2f')} / "
            f"{_fmt(p['gap_after_sentence_end_sec']['p10'], '.2f')} s |",
            f"| Sentences | {se['count']:,} |",
            f"| Sentence length (median / p90 / max) | {_fmt(se['words']['p50'])} / "
            f"{_fmt(se['words']['p90'])} / {_fmt(se['words']['max'])} words |",
            f"| Sentence duration (median / p90) | {_fmt(se['duration_sec']['p50'], '.1f')} / "
            f"{_fmt(se['duration_sec']['p90'], '.1f')} s |",
            f"| Sentences over 25 words | {_pct(se['share_over_25_words'])} |",
            f"| Unbroken speech between ≥0.5 s pauses (median / p90) | "
            f"{_fmt(s['speech_runs']['duration_sec']['p50'], '.1f')} / "
            f"{_fmt(s['speech_runs']['duration_sec']['p90'], '.1f')} s |",
            f"| Fillers and repeated words | {s['disfluency']['per_100_words']:.1f} per 100 words |",
            f"| Mean recognition confidence | {s['recognition_confidence']['mean_word_prob']:.2f} |",
            "",
            "Pause bins: " + ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in p["bins"].items()),
            "",
            "### Pause length as a sentence-end signal",
            "",
            "| Pause ≥ | Pauses | Are sentence ends | Sentence ends caught |",
            "|---|---|---|---|",
        ]
        for row in s["sentence_boundaries"]["table"]:
            lines.append(
                f"| {row['threshold_ms']} ms | {row['pauses_at_or_above']} | "
                f"{_pct(row['precision'])} | {_pct(row['recall'])} |"
            )
        lines += ["", "### Longest sentences", ""]
        for sent in se["longest"][:3]:
            lines.append(f"- *{sent['words']} words, {sent['duration_sec']:.1f}s, at "
                         f"{sent['start'] / 60:.1f} min:* {sent['text'][:400]}")

    if m.get("accuracy"):
        acc = m["accuracy"]
        lines += ["", "## Recognition accuracy", "",
                  f"Word error rate against the reference transcript: **{_pct(acc['wer'])}** "
                  f"({acc['reference_words']:,} reference words)."]

    v = m.get("voice", {})
    lines += ["", "## Voice profile (for speaking the translation in this voice)", ""]
    if v.get("measured"):
        lines += [
            "| Measure | Value |",
            "|---|---|",
            f"| Median pitch | {v['median_hz']:.0f} Hz |",
            f"| Typical pitch range (p10–p90) | {v['p10_hz']:.0f}–{v['p90_hz']:.0f} Hz |",
            f"| Expressiveness (p5–p95 range) | {v['range_semitones_p5_p95']:.1f} semitones |",
            f"| Clean, confidently recognised speech | {v['clean_speech_minutes']:.1f} min |",
            "",
        ]
        if v["reference_clips"]:
            lines.append("Reference clips (in `voice_clips/`), for cloning or voice conversion:")
            lines.append("")
            for clip in v["reference_clips"]:
                conf = (f", confidence {clip['mean_word_prob']:.2f}"
                        if clip.get("mean_word_prob") is not None else "")
                lines.append(f"- `{clip['file']}` ({clip['duration_sec']:.1f}s{conf})"
                             + (f": {clip['text'][:120]}" if clip["text"] else ""))
        else:
            lines.append("No clip met the quality bar (6–15 s, steady level).")
    else:
        lines.append("Not enough voiced speech to measure.")

    sb = m.get("sbpn")
    if sb:
        lines += ["", "## SBPN comparison (Nigerian-trained recogniser)", "",
                  f"Model: `{sb['model']}` · {sb['chunks']} chunks · licence CC BY-NC-SA 4.0 "
                  "(research use only).", ""]
        lines.append("Language per SBPN: " + ", ".join(
            f"{k} {_pct(val)}" for k, val in sb["language_share"].items()))
        lines.append("")
        lines.append(f"Whisper and SBPN disagree on **{_pct(sb['whisper_vs_sbpn_disagreement'])}** "
                     "of words (word error rate of one against the other).")
        if sb.get("wer_vs_reference"):
            w = sb["wer_vs_reference"]
            lines.append(f"Against the reference transcript: Whisper **{_pct(w['whisper'])}**, "
                         f"SBPN **{_pct(w['sbpn'])}** word error rate.")
        lines += ["", "### Passages where they disagree most (listen to these to judge)", ""]
        for r in sb["most_different_chunks"][:5]:
            lines += [f"- **{r['start'] / 60:.1f}–{r['end'] / 60:.1f} min** "
                      f"({r['differing_words']} words differ, {_pct(r['disagreement'])})",
                      f"  - Whisper: {r['whisper'][:300]}",
                      f"  - SBPN: {r['sbpn'][:300]}"]

    mix = c["language_mixing"]
    lines += ["", "## Language mixing", ""]
    if c.get("language_mixing_sbpn", {}).get("measured"):
        ms = c["language_mixing_sbpn"]
        lines.append(f"**SBPN:** not {ms['expected_language']} in "
                     f"**{_pct(ms['other_language_share'])}** of speech "
                     f"({', '.join(f'{k} {val:.0f}s' for k, val in ms['other_languages_sec'].items()) or 'none'}).")
        for w in ms["other_language_windows"][:15]:
            lines.append(f"- {w['start'] / 60:.1f}–{w['end'] / 60:.1f} min: {w['language']}")
        lines += ["", "**Whisper:**", ""]
    if mix.get("measured"):
        lines.append(
            f"Not {mix['expected_language']}: **{_pct(mix['other_language_share'])}** of speech; "
            f"unsure: {_pct(mix['uncertain_share'])}."
        )
        for w in mix["other_language_windows"][:15]:
            lines.append(f"- {w['start'] / 60:.1f}–{w['end'] / 60:.1f} min: "
                         f"{w['language']} ({w['prob']:.2f})")
    else:
        lines.append("Not measured (run without `--no-langid`).")

    lines += ["", "## Content", "", "### Scripture references", ""]
    if c["scripture"]:
        for ref in c["scripture"][:40]:
            lines.append(f"- {ref['time_sec'] / 60:.1f} min — **{ref['reference']}** "
                         f"(“{ref['as_spoken']}”)")
    else:
        lines.append("None detected.")

    cr = c["call_response"]
    lines += ["", "### Call-and-response and exclamations", ""]
    lines.append(", ".join(f"{k}: {v}" for k, v in cr["calls"].items()))
    lines.append("")
    lines.append(", ".join(f"{k}: {v}" for k, v in cr["exclamations"].items()))

    lines += ["", "### Recurring phrases (candidates for fixed translations)", ""]
    lines += [f"- “{p['phrase']}” ×{p['count']}" for p in c["phrases"][:20]] or ["None."]

    g = c["glossary"]
    lines += ["", "### Glossary candidates", "",
              "Names and capitalised terms: " + (", ".join(
                  f"{n['name']} ({n['count']})" for n in g["capitalised_names"][:30]) or "none"),
              "",
              "Religious terms: " + (", ".join(
                  f"{t} ({n})" for t, n in list(g["religious_terms"].items())[:30]) or "none")]

    if chart_files:
        lines += ["", "## Charts", ""]
        lines += [f"![{cf}](charts/{cf})" for cf in chart_files]

    lines += [
        "",
        "## Not yet measured",
        "",
        "- **Yoruba ÷ English duration ratio.** Needs the translation and Yoruba voice stages. "
        "`english_sentences.txt` in this folder is ready to feed into that step.",
        "",
        "## Caveats",
        "",
        "- Sentence ends come from the recogniser's punctuation, which is itself a guess.",
        "- Word timings are accurate to roughly ±0.1–0.2 s, so very short pauses are approximate.",
        "- Fillers (uh, um) are often dropped by the recogniser, so disfluency is undercounted.",
        "- Background and music are measured only in gaps of 1 s or more, trimmed by 0.3 s "
        "at each end so the room's echo of the voice isn't counted. Music detection is a "
        "heuristic (audible + tonal sound) and can't tell instruments from singing or chanting.",
        "- Yoruba stretches are transcribed as if they were English, so content counts "
        "there are unreliable; see Language mixing.",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- summary across recordings


SUMMARY_FIELDS = [
    ("preacher", lambda m: m["preacher"]),
    ("recording", lambda m: m["recording"]),
    ("minutes", lambda m: round(m["audio"]["duration_sec"] / 60, 1)),
    ("words", lambda m: m["delivery"].get("word_count")),
    ("wpm_overall", lambda m: m["delivery"].get("rate", {}).get("wpm_overall")),
    ("wpm_while_speaking", lambda m: m["delivery"].get("rate", {}).get("wpm_while_speaking")),
    ("wpm_busiest_minute", lambda m: m["delivery"].get("rate", {}).get("wpm_busiest_minute")),
    ("pause_median_s", lambda m: m["delivery"].get("pauses", {}).get("duration_sec", {}).get("p50")),
    ("best_boundary_pause_ms", lambda m: (m["delivery"].get("sentence_boundaries", {}).get("best") or {}).get("threshold_ms")),
    ("sentence_words_median", lambda m: m["delivery"].get("sentences", {}).get("words", {}).get("p50")),
    ("sentence_words_p90", lambda m: m["delivery"].get("sentences", {}).get("words", {}).get("p90")),
    ("sentence_secs_median", lambda m: m["delivery"].get("sentences", {}).get("duration_sec", {}).get("p50")),
    ("snr_db", lambda m: m["audio"]["snr_db"]),
    ("clipping_pct", lambda m: m["audio"]["clipping_fraction"] * 100),
    ("music_in_pauses_pct", lambda m: (m["audio"]["music_or_tone_in_pauses_fraction"] or 0) * 100),
    ("other_language_pct", lambda m: m["content"]["language_mixing"].get("other_language_share", 0) * 100),
    ("scripture_refs", lambda m: len(m["content"]["scripture"])),
    ("mean_word_confidence", lambda m: m["delivery"].get("recognition_confidence", {}).get("mean_word_prob")),
    ("wer_pct", lambda m: (m.get("accuracy") or {}).get("wer") and m["accuracy"]["wer"] * 100),
    ("pitch_median_hz", lambda m: m.get("voice", {}).get("median_hz")),
    ("clean_speech_min", lambda m: m.get("voice", {}).get("clean_speech_minutes")),
    ("sbpn_other_language_pct", lambda m: m["content"].get("language_mixing_sbpn", {}).get("other_language_share", 0) * 100 if m.get("sbpn") else None),
    ("whisper_vs_sbpn_disagreement_pct", lambda m: m["sbpn"]["whisper_vs_sbpn_disagreement"] * 100 if m.get("sbpn") else None),
    ("sbpn_wer_pct", lambda m: (m.get("sbpn") or {}).get("wer_vs_reference", {}).get("sbpn", 0) * 100 if (m.get("sbpn") or {}).get("wer_vs_reference") else None),
]


def write_summary(all_metrics: list[dict], out_dir: Path) -> None:
    rows = []
    for m in all_metrics:
        row = {}
        for name, fn in SUMMARY_FIELDS:
            v = fn(m)
            row[name] = round(v, 2) if isinstance(v, float) else v
        rows.append(row)

    with open(out_dir / "summary.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[n for n, _ in SUMMARY_FIELDS])
        writer.writeheader()
        writer.writerows(rows)

    # Pool raw measurements per preacher, then across everyone.
    groups: dict[str, list[dict]] = defaultdict(list)
    for m in all_metrics:
        if "_raw" in m["delivery"]:
            groups[m["preacher"]].append(m)
    if len(groups) > 1:
        groups["ALL PREACHERS"] = [m for ms in list(groups.values()) for m in ms]

    lines = ["# Sermon analysis summary", "",
             f"{len(all_metrics)} recording(s) analysed. Per-recording reports are in each "
             "recording's folder; `summary.csv` has one row per recording.", ""]
    if groups:
        lines += [
            "## Pooled by preacher",
            "",
            "| Preacher | Recordings | Minutes | Avg wpm | Busiest minute | Sentence words (median / p90) | Sentence secs (median / p90) | Suggested end-of-sentence pause |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for name, ms in groups.items():
            raws = [m["delivery"]["_raw"] for m in ms]
            words = sum(r["word_count"] for r in raws)
            dur = sum(r["duration_sec"] for r in raws)
            gaps = [(g, b) for r in raws for g, b in r["gaps"]]
            sw = [x for r in raws for x in r["sentence_words"]]
            ss = [x for r in raws for x in r["sentence_secs"]]
            best = speech_mod.best_threshold(speech_mod.boundary_table(gaps))
            busiest = max(m["delivery"]["rate"]["wpm_busiest_minute"] or 0 for m in ms)
            lines.append(
                f"| {name} | {len(ms)} | {dur / 60:.0f} | {words / dur * 60:.0f} | {busiest:.0f} | "
                f"{np.median(sw):.0f} / {np.percentile(sw, 90):.0f} | "
                f"{np.median(ss):.1f} / {np.percentile(ss, 90):.1f} | "
                f"{best['threshold_ms'] if best else 'n/a'} ms |"
            )
    lines += ["", "## Recordings", "",
              "| " + " | ".join(n for n, _ in SUMMARY_FIELDS[:8]) + " |",
              "|" + "---|" * 8]
    for row in rows:
        lines.append("| " + " | ".join(
            f"[{row['recording']}]({row['preacher']}/{row['recording']}/report.md)"
            if n == "recording" else ("n/a" if row[n] is None else str(row[n]))
            for n, _ in SUMMARY_FIELDS[:8]) + " |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
