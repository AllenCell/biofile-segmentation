#!/usr/bin/env python3
"""Build a narrated MP4 walkthrough from a recipe's per-page screenshots + a cue sheet.

Companion to ``narrate_demo.py`` (which narrates a *live recording*). This one
builds the video from the **screenshots** every training recipe already ships
(``assets/<recipe>/1.png``, ``2a.png`` …) — so a narrated walkthrough can be
produced even when live GUI recording isn't possible. Each slide is held for the
length of its narration (audio-led), and an ``.srt`` matched to the final video
is emitted alongside.

This is authoring tooling for the ``/demo-gui`` skill — **not** a BFS2 runtime
dependency; it's never imported by the pipeline. It needs ``ffmpeg`` (found via
``imageio_ffmpeg`` if not on PATH) and a text-to-speech backend.

TTS backends (``--tts``):
  * ``sapi``     — Windows Speech API via PowerShell (offline, always present on
                   Windows / WSL-with-interop). Pick a voice with ``--voice`` and
                   speed with ``--rate`` (-10..10).
  * ``voicebox`` — local Voicebox REST (``POST /generate``); ``--voice`` = profile id.
  * ``none``     — no audio; slides are paced by an estimated reading time so the
                   silent MP4 + SRT can be voiced over by hand.

Cue sheet (JSON), paths relative to the sheet::

    {
      "recipe": "3d-spheroid-thickness-pipeline",
      "width": 1920, "height": 1080, "fps": 25,
      "slides": [
        {"image": "1.png",  "text": "In Load Data, point BFS2 at a spheroid file ..."},
        {"image": "2a.png", "text": "On the Preprocess Black Reference tab ..."}
      ]
    }

Usage::

    python narrate_slideshow.py cues.json -o out.mp4 --tts sapi --voice "David"
    python narrate_slideshow.py cues.json -o out.mp4 --tts none      # silent + SRT
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import wave
from pathlib import Path

MIN_SLIDE_S = 2.0
PAD_S = 0.6  # trailing hold after narration ends
DEFAULT_VOICEBOX = "http://127.0.0.1:17493"


def _ffmpeg() -> str:
    from shutil import which

    exe = which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        sys.exit("error: ffmpeg not found (install ffmpeg or `pip install imageio-ffmpeg`).")


def _run(cmd: list[str]) -> None:
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(cmd[:3])} …\n{p.stderr[-1500:]}")


def _wav_seconds(path: Path) -> float:
    try:
        with wave.open(str(path)) as w:
            return w.getnframes() / float(w.getframerate())
    except (wave.Error, OSError):
        return 0.0


def _srt_ts(sec: float) -> str:
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


# --------------------------------------------------------------------------- #
# TTS backends -> write a WAV, return True on success
# --------------------------------------------------------------------------- #
def _tts_sapi(text: str, out_wav: Path, voice: str, rate: int) -> bool:
    """Synthesize via Windows SAPI (PowerShell). Text/paths passed via env to
    avoid PowerShell quoting pitfalls. ``out_wav`` must be a Windows-visible path."""
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
        tf.write(text)
        txt_path = tf.name
    win_txt = subprocess.run(["wslpath", "-w", txt_path], capture_output=True, text=True).stdout.strip()
    win_wav = subprocess.run(["wslpath", "-w", str(out_wav)], capture_output=True, text=True).stdout.strip()
    ps = (
        "Add-Type -AssemblyName System.Speech;"
        "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
        f"$s.Rate={int(rate)};"
        + (f"try{{$s.SelectVoice('{voice}')}}catch{{}};" if voice else "")
        + "$s.SetOutputToWaveFile($env:WAV_OUT);"
        "$s.Speak([IO.File]::ReadAllText($env:TXT_IN));$s.Dispose()"
    )
    env = {**os.environ, "TXT_IN": win_txt, "WAV_OUT": win_wav}
    try:
        subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps], env=env, capture_output=True, text=True)
    finally:
        os.unlink(txt_path)
    return out_wav.exists() and out_wav.stat().st_size > 1024


def _tts_voicebox(text: str, out_wav: Path, profile: str, base_url: str) -> bool:
    body = json.dumps({"text": text, "profile_id": profile, "language": "en"}).encode()
    req = urllib.request.Request(f"{base_url}/generate", data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            payload = r.read()
    except urllib.error.URLError as e:
        print(f"  ! Voicebox failed ({e})", file=sys.stderr)
        return False
    out_wav.write_bytes(payload)
    return out_wav.stat().st_size > 1024


def _estimate_seconds(text: str) -> float:
    # ~155 wpm reading pace for the silent/--no-tts fallback.
    return max(MIN_SLIDE_S, len(text.split()) / 155.0 * 60.0)


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #
def build(cue_path: Path, out_path: Path, *, tts: str, voice: str, rate: int, voicebox_url: str) -> None:
    sheet = json.loads(cue_path.read_text())
    slides = sheet.get("slides", [])
    if not slides:
        sys.exit("error: cue sheet has no 'slides'.")
    W, H, fps = int(sheet.get("width", 1920)), int(sheet.get("height", 1080)), int(sheet.get("fps", 25))
    ff = _ffmpeg()
    # WAVs must live on a Windows-visible path for the SAPI backend.
    wav_dir = Path("/mnt/c/Users") / os.environ.get("USER", "Public")
    wav_dir = wav_dir if (tts == "sapi" and wav_dir.exists()) else None

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        segs: list[Path] = []
        srt: list[str] = []
        t_final = 0.0
        for i, slide in enumerate(slides):
            img = (cue_path.parent / slide["image"]).resolve()
            if not img.exists():
                sys.exit(f"error: slide image not found: {img}")
            text = (slide.get("text") or "").strip()

            audio: Path | None = None
            adur = 0.0
            if text and tts != "none":
                wav = (wav_dir or work) / f"cue_{i:03d}.wav"
                print(f"[tts:{tts}] slide {i} ({slide['image']}): {text[:60]}…")
                ok = (
                    _tts_sapi(text, wav, voice, rate)
                    if tts == "sapi"
                    else _tts_voicebox(text, wav, voice, voicebox_url)
                )
                if ok:
                    audio, adur = wav, _wav_seconds(wav)
            dur = max(adur + PAD_S, _estimate_seconds(text) if not audio else MIN_SLIDE_S, MIN_SLIDE_S)

            seg = work / f"seg_{i:03d}.mp4"
            vf = (
                f"scale={W}:{H}:force_original_aspect_ratio=decrease,"
                f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,fps={fps}"
            )
            cmd = [ff, "-y", "-loop", "1", "-t", f"{dur:.3f}", "-i", str(img)]
            if audio is not None:
                cmd += [
                    "-i",
                    str(audio),
                    "-filter_complex",
                    f"[0:v]{vf}[v];[1:a]apad,atrim=0:{dur:.3f}[a]",
                    "-map",
                    "[v]",
                    "-map",
                    "[a]",
                ]
            else:
                cmd += [
                    "-f",
                    "lavfi",
                    "-t",
                    f"{dur:.3f}",
                    "-i",
                    "anullsrc=r=44100:cl=stereo",
                    "-filter_complex",
                    f"[0:v]{vf}[v]",
                    "-map",
                    "[v]",
                    "-map",
                    "1:a",
                ]
            cmd += [
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-t",
                f"{dur:.3f}",
                str(seg),
            ]
            _run(cmd)
            segs.append(seg)
            if text:
                srt.append(f"{len(srt) + 1}\n{_srt_ts(t_final)} --> {_srt_ts(t_final + (adur or dur))}\n{text}\n")
            t_final += dur
            if wav_dir and audio:
                audio.unlink(missing_ok=True)

        listing = work / "concat.txt"
        listing.write_text("".join(f"file '{s}'\n" for s in segs))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        _run(
            [
                ff,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(listing),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(out_path),
            ]
        )
        out_path.with_suffix(".srt").write_text("\n".join(srt))
        print(f"\n✓ narrated video: {out_path}")
        print(f"✓ synced captions: {out_path.with_suffix('.srt')}")
        if tts == "none":
            print("  (silent — paced for narration; add voice-over from the SRT)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Narrated MP4 from recipe screenshots + a cue sheet.")
    ap.add_argument("cues")
    ap.add_argument("-o", "--output")
    ap.add_argument("--tts", choices=["sapi", "voicebox", "none"], default="sapi")
    ap.add_argument("--voice", default="", help="SAPI voice name or Voicebox profile id")
    ap.add_argument("--rate", type=int, default=0, help="SAPI speaking rate -10..10")
    ap.add_argument("--voicebox", default=DEFAULT_VOICEBOX)
    args = ap.parse_args()
    cue_path = Path(args.cues).resolve()
    out_path = Path(args.output).resolve() if args.output else cue_path.with_name(cue_path.stem + "_narrated.mp4")
    build(cue_path, out_path, tts=args.tts, voice=args.voice, rate=args.rate, voicebox_url=args.voicebox)


if __name__ == "__main__":
    main()
