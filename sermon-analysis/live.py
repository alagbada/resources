#!/usr/bin/env python3
"""Live English → Yoruba interpreter: speak into the microphone, hear and read Yoruba.

    python live.py                       # then open http://localhost:8765 and press Start
    python live.py --translator afrinllb # fastest translator (good on a laptop without a GPU)
    python live.py --simulate sermon.m4a # feed a recording at real speed, no browser (testing)

Each sentence is cut at your pause (--pause, default 0.5 s; analyze.py measures yours),
recognised (Whisper), translated with the reviewed numbers, glossary and corrections, and
spoken by the Yoruba voice. Every session's audio and sentences are saved in
recordings/live/ so they can be analysed and reviewed afterwards.

Use earphones: if the Yoruba plays from the speakers, the microphone hears it too.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import sys
import time
from pathlib import Path

import numpy as np

from sermon_analysis import live

HERE = Path(__file__).resolve().parent


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def default_translator() -> str:
    try:
        import torch
        import llama_cpp  # noqa: F401
        if torch.cuda.is_available():
            return "afriquegemma-12b-q4"
    except ImportError:
        pass
    return "afrinllb"


# ------------------------------------------------------------------ browser mode


def serve(engine: live.LiveInterpreter, args) -> None:
    from aiohttp import WSMsgType, web

    page = (HERE / "live_app" / "index.html").read_text(encoding="utf-8")
    busy = {"session": None}

    async def index(_request):
        return web.Response(text=page, content_type="text/html")

    async def ws_handler(request):
        ws = web.WebSocketResponse(max_msg_size=8 * 1024 * 1024)
        await ws.prepare(request)
        loop = asyncio.get_running_loop()
        outbox: asyncio.Queue = asyncio.Queue()

        def emit(event: dict):  # called from the worker thread
            if "wav" in event:
                event = {**event, "wav": base64.b64encode(event["wav"]).decode()}
            loop.call_soon_threadsafe(outbox.put_nowait, event)

        async def sender():
            while True:
                event = await outbox.get()
                if event is None:
                    return
                await ws.send_str(json.dumps(event, ensure_ascii=False))

        send_task = asyncio.create_task(sender())
        await ws.send_str(json.dumps({"type": "ready", **engine.names, "pause": args.pause}))
        session = None
        try:
            async for msg in ws:
                if msg.type == WSMsgType.BINARY and session:
                    chunk = np.frombuffer(msg.data, dtype="<f4")
                    await loop.run_in_executor(None, session.feed, chunk)
                elif msg.type == WSMsgType.TEXT:
                    cmd = json.loads(msg.data)
                    if cmd.get("type") == "start" and session is None:
                        if busy["session"] is not None:
                            await ws.send_str(json.dumps({"type": "error", "message":
                                                          "another session is running"}))
                            continue
                        pause = float(cmd.get("pause") or args.pause)
                        session = live.Session(engine, emit, pause=pause,
                                               max_seconds=args.max_seconds, save_dir=args.save_dir)
                        busy["session"] = session
                        log(f"session started (pause {pause:.2f} s)")
                        emit({"type": "started", "pause": pause})
                    elif cmd.get("type") == "stop" and session:
                        summary = await loop.run_in_executor(None, session.stop)
                        busy["session"] = session = None
                        log(f"session stopped: {summary}")
                        emit({"type": "stopped", **summary})
        finally:
            if session:
                await loop.run_in_executor(None, session.stop)
                busy["session"] = None
            outbox.put_nowait(None)
            await send_task
        return ws

    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_get("/ws", ws_handler)
    ssl_ctx = None
    if args.cert and args.key:
        import ssl
        ssl_ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        ssl_ctx.load_cert_chain(args.cert, args.key)
    scheme = "https" if ssl_ctx else "http"
    log(f"\nOpen {scheme}://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:"
        f"{args.port} in Chrome, Edge or Firefox and press Start.\n")
    web.run_app(app, host=args.host, port=args.port, ssl_context=ssl_ctx, print=None)


# ------------------------------------------------------------------ simulation mode


def simulate(engine: live.LiveInterpreter, args) -> int:
    """Feed a recording in real time, as if spoken now, and report what a listener got."""
    from sermon_analysis import audio as audio_mod
    from sermon_analysis.voice import write_wav

    samples = audio_mod.load(str(args.simulate))
    out_dir = args.output / args.simulate.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    events = []
    session = live.Session(engine, events.append, pause=args.pause, max_seconds=args.max_seconds,
                           save_dir=None)
    step = int(0.1 * live.SR)
    log(f"playing {len(samples) / live.SR:.1f} s of audio in real time…")
    t0 = time.time()
    for i in range(0, len(samples), step):
        session.feed(samples[i:i + step])
        # Keep to real time: chunk i is "spoken" at t0 + i / SR.
        ahead = t0 + (i + step) / live.SR - time.time()
        if ahead > 0:
            time.sleep(ahead)
    summary = session.stop()

    # What a listener heard: each Yoruba clip from the moment it was ready (or after the
    # previous clip finished), over the English.
    rate = engine.voice.rate
    eng = audio_mod.load(str(args.simulate), rate)
    mix = 0.25 * eng / (np.abs(eng).max() or 1.0)
    ear = np.zeros_like(mix)
    free_at, lines = 0.0, []
    for r in session.records:
        import io
        import wave

        with wave.open(io.BytesIO(next(e["wav"] for e in events
                                       if e.get("type") == "yoruba" and e["id"] == r["id"]))) as w:
            clip = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32767
        ready = r["end"] + r["delay_after_speaker_stopped"]
        play = max(ready, free_at)
        free_at = play + len(clip) / rate
        a = int(play * rate)
        if a + len(clip) > len(ear):
            ear = np.concatenate([ear, np.zeros(a + len(clip) - len(ear), dtype=np.float32)])
            mix = np.concatenate([mix, np.zeros(len(ear) - len(mix), dtype=np.float32)])
        ear[a:a + len(clip)] += clip
        r["plays_at"] = round(play, 2)
        lines += [f"**{r['id']}.** {r['start']:.1f}–{r['end']:.1f} s · Yoruba ready "
                  f"{r['delay_after_speaker_stopped']:.1f} s after you stopped (recognise "
                  f"{r['asr_seconds']:.1f} + translate {r['translate_seconds']:.1f} + voice "
                  f"{r['voice_seconds']:.1f} s, after a {args.pause:.2f} s pause) · plays at {play:.1f} s",
                  "", f"- EN: {r['english']}", f"- YO: {r['yoruba']}"]
        if r["corrected"]:
            lines.append(f"- corrected: {', '.join(r['corrected'])}")
        if r["numbers_not_in_table"]:
            lines.append(f"- ⚠ numbers not in the reviewed table: {', '.join(r['numbers_not_in_table'])}")
        if r["glossary_missed"]:
            lines.append(f"- ⚠ glossary term not used: {', '.join(r['glossary_missed'])}")
        lines.append("")
    write_wav(out_dir / "live_listener.wav", (mix + ear) / max(1.0, np.abs(mix + ear).max()), rate)
    skipped = [e for e in events if e.get("type") == "skipped"]
    head = [f"# Live simulation: {args.simulate.name}", "",
            f"Fed in real time on this machine ({engine.device}): Whisper → {engine.names['translator']} → "
            f"{engine.names['voice']}. Sentence end = pause of {args.pause:.2f} s.", "",
            "| Measure | Value |", "|---|---|",
            f"| Sentences | {summary['sentences']} (+{len(skipped)} skipped as noise) |"]
    if session.records:
        head += [f"| Yoruba ready after you stopped speaking (median / max) | "
                 f"{summary['delay_median']:.1f} s / {summary['delay_max']:.1f} s |",
                 f"| Recognise / translate / voice (median) | {summary['asr_median']:.1f} / "
                 f"{summary['translate_median']:.1f} / {summary['voice_median']:.1f} s |"]
    head += ["", "Listen: `live_listener.wav` (English quietly underneath, Yoruba as it arrived).", ""]
    (out_dir / "report.md").write_text("\n".join(head + lines) + "\n", encoding="utf-8")
    (out_dir / "sentences.json").write_text(json.dumps(session.records, ensure_ascii=False,
                                                       indent=1), encoding="utf-8")
    log(f"done: {out_dir / 'report.md'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--translator", default=None,
                    help="afriquegemma-12b-q4 (best; needs a GPU to be quick) or afrinllb "
                         "(fast on any computer). Default: AfriqueGemma if a GPU is found.")
    ap.add_argument("--asr-model", default="small", help="Whisper model: base, small, medium…")
    ap.add_argument("--prompt", default=None, help="names/terms to hint to the recogniser")
    ap.add_argument("--pause", type=float, default=0.5,
                    help="silence (s) that ends a sentence (default 0.5)")
    ap.add_argument("--max-seconds", type=float, default=15.0,
                    help="cut unbroken speech after this long (default 15)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--host", default="127.0.0.1",
                    help="0.0.0.0 to let other devices on the network connect")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--cert", help="HTTPS certificate (phones need HTTPS to use the microphone)")
    ap.add_argument("--key", help="HTTPS key")
    ap.add_argument("--save-dir", type=Path, default=HERE / "recordings" / "live")
    ap.add_argument("--simulate", type=Path, help="feed this recording in real time instead")
    ap.add_argument("-o", "--output", type=Path, default=HERE / "output" / "live_simulation")
    args = ap.parse_args()

    engine = live.LiveInterpreter(args.translator or default_translator(), args.asr_model,
                                  args.device, args.prompt, log)
    if args.simulate:
        return simulate(engine, args)
    serve(engine, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
