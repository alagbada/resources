#!/usr/bin/env python3
"""Measure how preachers speak, to set the parameters of a live English → Yoruba
speech-to-speech translation pipeline.

Usage:
    python analyze.py recordings/ -o output/
    python analyze.py recordings/pastor_a/sunday.mp3 --model medium

Recordings are grouped by preacher using their folder name:
    recordings/<preacher>/<sermon>.wav|mp3|m4a|flac|ogg|opus|aac|webm|mp4
Optional reference transcript for accuracy testing, next to the audio:
    recordings/<preacher>/<sermon>.ref.txt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from sermon_analysis import audio as audio_mod
from sermon_analysis import content, report, sbpn, speech, transcribe, voice

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".webm", ".mp4", ".wma"}


def find_recordings(path: Path) -> list[tuple[str, Path]]:
    """(preacher, file) pairs. The preacher is the parent folder name."""
    if path.is_file():
        return [(path.parent.name or "unknown", path)]
    files = sorted(p for p in path.rglob("*") if p.suffix.lower() in AUDIO_EXTS)
    out = []
    for f in files:
        rel = f.relative_to(path)
        preacher = rel.parts[0] if len(rel.parts) > 1 else "unknown"
        out.append((preacher, f))
    return out


def analyze_one(preacher: str, path: Path, out_root: Path, args, get_model, get_sbpn) -> dict:
    out_dir = out_root / preacher / path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n== {preacher} / {path.name}", file=sys.stderr)

    info = audio_mod.probe(str(path))
    samples = audio_mod.load(str(path))
    print(f"   {len(samples) / audio_mod.SAMPLE_RATE / 60:.1f} min; detecting speech…",
          file=sys.stderr)
    speech_regions = audio_mod.detect_speech(samples)
    audio_metrics = audio_mod.analyze(samples, speech_regions)

    # Transcription is the slow part: reuse a cached one unless --force or the model changed.
    cache = out_dir / "transcript.json"
    cached = json.loads(cache.read_text()) if cache.exists() else None
    if (cached and not args.force and cached.get("model") == args.model
            and cached.get("language", "en") == args.language):
        print("   using cached transcript", file=sys.stderr)
        segments, lang_windows = cached["segments"], cached.get("language_windows")
    else:
        print(f"   transcribing with Whisper '{args.model}'…", file=sys.stderr)
        t0 = time.time()
        segments = transcribe.transcribe(get_model(), samples, args.language, args.prompt)
        print(f"   transcribed in {time.time() - t0:.0f}s", file=sys.stderr)
        lang_windows = None
    if lang_windows is None and not args.no_langid:
        print("   detecting spoken language per stretch…", file=sys.stderr)
        lang_windows = transcribe.detect_languages(get_model(), samples, segments)
    cache.write_text(json.dumps(
        {"model": args.model, "language": args.language, "segments": segments,
         "language_windows": lang_windows}))

    full_text = " ".join(s["text"] for s in segments)
    (out_dir / "transcript.txt").write_text(
        "\n".join(f"[{s['start'] / 60:6.2f}] {s['text']}" for s in segments) + "\n")

    delivery = speech.analyze(segments, audio_metrics["duration_sec"],
                              audio_metrics["speech_time_sec"])
    sentences = speech.split_sentences(speech.all_words(segments))
    (out_dir / "english_sentences.txt").write_text(
        "\n".join(s["text"] for s in sentences) + "\n")

    metrics = {
        "preacher": preacher,
        "recording": path.stem,
        "source": str(path),
        "model": args.model,
        "file": info,
        "audio": audio_metrics,
        "delivery": delivery,
        "content": {
            "scripture": content.find_scripture(segments),
            "call_response": content.find_call_response(segments),
            "phrases": content.frequent_phrases(segments),
            "glossary": content.glossary_candidates(segments),
            "language_mixing": content.language_mixing(lang_windows or [],
                                                       expected=args.language or "en"),
        },
    }

    ref = path.with_suffix(".ref.txt")
    reference = ref.read_text() if ref.exists() else None
    if reference:
        metrics["accuracy"] = content.word_error_rate(reference, full_text)

    # Voice profile: pitch, and clean clips of the preacher for voice cloning/conversion.
    metrics["voice"] = voice.pitch_profile(samples, speech_regions)
    metrics["voice"]["clean_speech_minutes"] = voice.clean_speech_minutes(segments)
    clips = []
    if (args.language or "en") == "en":
        clips = voice.pick_reference_clips(segments, audio_metrics["loudness_per_sec_dbfs"],
                                           count=args.clips)
    if not clips:  # e.g. a Yoruba translator's recording: choose by audio quality alone
        clips = voice.pick_clips_from_speech(speech_regions,
                                             audio_metrics["loudness_per_sec_dbfs"],
                                             count=args.clips)
    if clips:
        clip_dir = out_dir / "voice_clips"
        clip_dir.mkdir(exist_ok=True)
        rate = min(info["sample_rate"] or 24000, 24000)
        hq = audio_mod.load(str(path), rate=rate)
        for i, c in enumerate(clips, 1):
            name = f"clip_{i:02d}_{int(c['start'] // 60):02d}m{int(c['start'] % 60):02d}s.wav"
            voice.write_wav(clip_dir / name, hq[int(c["start"] * rate):int(c["end"] * rate)], rate)
            c["file"] = f"voice_clips/{name}"
            c["sample_rate"] = rate
    metrics["voice"]["reference_clips"] = clips

    # Optional second recogniser trained on Nigerian speech.
    sbpn_windows = None
    if args.sbpn != "off":
        sbpn_cache = out_dir / "sbpn.json"
        model_id = sbpn.MODELS[args.sbpn]
        cached_sbpn = json.loads(sbpn_cache.read_text()) if sbpn_cache.exists() else None
        if cached_sbpn and not args.force and cached_sbpn.get("model") == model_id:
            print("   using cached SBPN transcript", file=sys.stderr)
            sbpn_chunks = cached_sbpn["chunks"]
        else:
            print(f"   transcribing with SBPN ({args.sbpn})…", file=sys.stderr)
            sbpn_chunks = sbpn.transcribe_chunks(get_sbpn(), samples,
                                                 sbpn.make_chunks(speech_regions))
            sbpn_cache.write_text(json.dumps({"model": model_id, "chunks": sbpn_chunks}))
        (out_dir / "sbpn_transcript.txt").write_text("\n".join(
            f"[{c['start'] / 60:6.2f}] <{c['language']}> {c['text']}" for c in sbpn_chunks) + "\n")
        metrics["sbpn"] = sbpn.compare(sbpn_chunks, segments, reference)
        metrics["sbpn"]["model"] = model_id
        sbpn_windows = sbpn.as_language_windows(sbpn_chunks)
        metrics["content"]["language_mixing_sbpn"] = content.language_mixing(
            sbpn_windows, expected=args.language or "en")

    chart_files = report.charts(metrics, speech_regions, sbpn_windows or lang_windows,
                                out_dir / "charts")
    (out_dir / "report.md").write_text(report.recording_report(metrics, chart_files))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    print(f"   report: {out_dir / 'report.md'}", file=sys.stderr)
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="a recording, or a folder of preacher folders")
    ap.add_argument("-o", "--output", type=Path, default=Path("output"))
    ap.add_argument("--model", default="small",
                    help="Whisper model: tiny, base, small, medium, large-v3, … (default: small). "
                         "Larger is more accurate and slower.")
    ap.add_argument("--language", default="en", help="language the sermon is preached in")
    ap.add_argument("--device", default="auto", help="cpu, cuda or auto")
    ap.add_argument("--compute-type", default="int8",
                    help="int8 (fast on CPU), float16 (GPU), float32")
    ap.add_argument("--prompt", default=None,
                    help="hint text for the recogniser, e.g. names and terms the preacher uses")
    ap.add_argument("--no-langid", action="store_true",
                    help="skip per-stretch language detection (faster)")
    ap.add_argument("--force", action="store_true", help="re-transcribe even if cached")
    ap.add_argument("--sbpn", choices=["off", "base", "large"], default="off",
                    help="also run SBPN (Nigerian English/Yoruba/Pidgin/Hausa/Igbo recogniser) "
                         "to map languages and compare with Whisper. Needs nemo_toolkit[asr]. "
                         "Licence: non-commercial research use only.")
    ap.add_argument("--clips", type=int, default=5,
                    help="number of clean voice clips to export per recording (default 5)")
    args = ap.parse_args()

    recordings = find_recordings(args.input)
    if not recordings:
        print(f"No audio files found in {args.input}", file=sys.stderr)
        return 1
    args.output.mkdir(parents=True, exist_ok=True)

    if args.sbpn != "off" and not sbpn.available():
        print('SBPN needs NVIDIA NeMo: pip install "nemo_toolkit[asr]"', file=sys.stderr)
        return 1
    if args.sbpn != "off":
        print("Note: SBPN is licensed CC BY-NC-SA 4.0 for research use only.", file=sys.stderr)

    model = None
    sbpn_model = None

    def get_sbpn():
        nonlocal sbpn_model
        if sbpn_model is None:
            sbpn_model = sbpn.load_model(args.sbpn)
        return sbpn_model

    def get_model():
        nonlocal model
        if model is None:
            model = transcribe.load_model(args.model, args.device, args.compute_type)
        return model

    results, failed = [], []
    for preacher, path in recordings:
        try:
            results.append(analyze_one(preacher, path, args.output, args, get_model, get_sbpn))
        except Exception as exc:  # keep going with the other recordings
            print(f"   FAILED: {exc}", file=sys.stderr)
            failed.append((path, exc))

    if results:
        report.write_summary(results, args.output)
        print(f"\nSummary: {args.output / 'summary.md'}", file=sys.stderr)
    if failed:
        print(f"{len(failed)} recording(s) failed:", file=sys.stderr)
        for path, exc in failed:
            print(f"  {path}: {exc}", file=sys.stderr)
    return 0 if not failed else 2


if __name__ == "__main__":
    sys.exit(main())
