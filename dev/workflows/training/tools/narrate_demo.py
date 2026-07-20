#!/usr/bin/env python3
"""Turn a screen recording + a narration cue sheet into a narrated, synced MP4.

This is **authoring tooling for the `/demo-gui` skill** — it produces the
YouTube-ready training-recipe walkthroughs. It is NOT a BFS2 runtime dependency
and is never imported by the pipeline; it only needs ``ffmpeg``/``ffprobe`` on
PATH and (optionally) a local Voicebox instance for text-to-speech.

Sync strategy — **audio-led retiming.** A recorded step and its narration are
almost never the same length, so we make the *video wait for the voice*: each
cue defines a segment of the source video; if the synthesized narration is
longer than that segment, we freeze the segment's last frame until the voice
finishes before advancing. Narration for step *i* therefore always plays over
step *i*'s frames, perfectly aligned. The script also emits an ``.srt`` whose
timings match the final (retimed) video.

Cue sheet (JSON) — the `/demo-gui` skill writes this as it drives the GUI::

    {
      "video": "01_load_data.gif",          # or .mp4; path relative to the sheet
      "fps": 15,
      "cues": [
        {"t": 0.0,  "text": "In Load Data, we point BFS2 at the zarr folder."},
        {"t": 6.5,  "text": "Only the .zarr stores are found; .geff exports are skipped."},
        {"t": 12.0, "text": "We select the first file and set timepoints one to three."}
      ]
    }

``t`` is the start time (seconds) of the cue in the *source* recording. Text may
be empty to mark a silent hold.

Voice-over uses Voicebox (github.com/jamiepine/voicebox): local-first, MIT.
Default API ``http://127.0.0.1:17493``, ``POST /generate`` with
``{text, profile_id, language}``. Pick a voice with ``--profile`` (list them
with ``GET /profiles`` or ``--list-voices``). Without Voicebox (or with
``--no-tts``) the script still produces a correctly-paced silent MP4 + SRT you
can voice over by hand.

Usage::

    python narrate_demo.py cues.json -o 01_load_data_narrated.mp4 \
        --profile <voicebox_profile_id> --language en

    python narrate_demo.py --list-voices          # print Voicebox profiles
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_VOICEBOX = "http://127.0.0.1:17493"
MIN_SEGMENT_S = 0.4  # never let a segment be shorter than this


# --------------------------------------------------------------------------- #
# small subprocess / ffmpeg helpers
# --------------------------------------------------------------------------- #
def _require(tool: str) -> None:
    if shutil.which(tool) is None:
        sys.exit(f"error: '{tool}' not found on PATH — install ffmpeg (provides ffmpeg + ffprobe).")


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr[-2000:]}")


def _duration(path: Path, *, strict: bool = False) -> float:
    """Media duration in seconds via ffprobe.

    With ``strict=True`` (used for the source video, whose duration gates cue
    validation and the last segment's bounds), an ffprobe failure or empty
    result is fatal rather than a silent 0.0 — a bogus 0 would bypass the
    "cue within duration" check and produce a reversed final segment. For
    optional inputs (a per-cue narration wav) a failure degrades to 0.0.
    """
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        if strict:
            sys.exit(f"error: ffprobe could not read a duration for {path}: {proc.stderr.strip()[:200]}")
        return 0.0
    try:
        return float(proc.stdout.strip())
    except ValueError:
        if strict:
            sys.exit(f"error: ffprobe returned a non-numeric duration for {path}: {proc.stdout.strip()!r}")
        return 0.0


def _srt_ts(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


# --------------------------------------------------------------------------- #
# Voicebox TTS
# --------------------------------------------------------------------------- #
def list_voices(base_url: str) -> None:
    try:
        with urllib.request.urlopen(f"{base_url}/profiles", timeout=10) as resp:
            print(resp.read().decode("utf-8", "replace"))
    except urllib.error.URLError as exc:
        sys.exit(f"error: could not reach Voicebox at {base_url}/profiles ({exc}). Is Voicebox running?")


def synth(text: str, out_wav: Path, base_url: str, profile_id: str, language: str) -> bool:
    """Synthesize `text` to `out_wav` via Voicebox. Returns True on success.

    Voicebox's /generate may return raw audio bytes or JSON referencing a file;
    handle both so we don't hard-depend on one build's response shape.
    """
    body = json.dumps({"text": text, "profile_id": profile_id, "language": language}).encode()
    req = urllib.request.Request(
        f"{base_url}/generate",
        data=body,
        headers={"Content-Type": "application/json", "Accept": "audio/wav, application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            ctype = resp.headers.get("Content-Type", "")
            payload = resp.read()
    except urllib.error.URLError as exc:
        print(f"  ! TTS failed ({exc}); leaving this step silent.", file=sys.stderr)
        return False

    if "audio" in ctype or payload.startswith((b"RIFF", b"OggS", b"\xff\xfb", b"ID3")):
        out_wav.write_bytes(payload)
        return True
    # JSON response: look for a path or a URL to the audio.
    try:
        meta = json.loads(payload.decode("utf-8", "replace"))
    except json.JSONDecodeError:
        print("  ! Unrecognized /generate response; leaving this step silent.", file=sys.stderr)
        return False
    if not isinstance(meta, dict):
        print(f"  ! /generate returned non-object JSON ({type(meta).__name__}); silent.", file=sys.stderr)
        return False
    src = meta.get("path") or meta.get("file") or meta.get("audio_path") or meta.get("url")
    if not src:
        print(f"  ! /generate returned no audio path: {meta}", file=sys.stderr)
        return False
    if str(src).startswith(("http://", "https://")):
        try:
            with urllib.request.urlopen(src, timeout=120) as a:
                out_wav.write_bytes(a.read())
        except urllib.error.URLError as exc:
            print(f"  ! Could not fetch audio {src} ({exc}); silent.", file=sys.stderr)
            return False
    else:
        p = Path(src)
        if not p.exists():
            print(f"  ! Voicebox audio path missing: {p}; silent.", file=sys.stderr)
            return False
        out_wav.write_bytes(p.read_bytes())
    return True


# --------------------------------------------------------------------------- #
# core: build the narrated, retimed video
# --------------------------------------------------------------------------- #
def normalize_source(video: Path, fps: int, work: Path) -> Path:
    """Re-encode the recording (gif or mp4) to a uniform mp4 for frame-accurate cuts."""
    out = work / "source.mp4"
    _run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video),
            "-r",
            str(fps),
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",  # even dims for yuv420p/h264
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-an",
            str(out),
        ]
    )
    return out


def build_segment(src: Path, t0: float, t1: float, audio: Path | None, target: float, fps: int, out: Path) -> None:
    """One segment: source[t0:t1], last frame frozen to `target`, narration over it."""
    extra = max(0.0, target - (t1 - t0))
    vfilter = f"trim=start={t0:.3f}:end={t1:.3f},setpts=PTS-STARTPTS"
    if extra > 0.01:
        vfilter += f",tpad=stop_mode=clone:stop_duration={extra:.3f}"
    cmd = ["ffmpeg", "-y", "-i", str(src)]
    if audio is not None:
        cmd += ["-i", str(audio)]
    cmd += ["-filter_complex", f"[0:v]{vfilter}[v]"]
    if audio is not None:
        # pad narration with trailing silence to fill the segment, hard-cut to target
        cmd[-1] += f";[1:a]apad,atrim=0:{target:.3f},asetpts=PTS-STARTPTS[a]"
        maps = ["-map", "[v]", "-map", "[a]"]
    else:
        # No narration: add a silent track as the 2nd input (index 1, since no
        # audio input was appended above) and map it.
        cmd += ["-f", "lavfi", "-t", f"{target:.3f}", "-i", "anullsrc=r=44100:cl=stereo"]
        maps = ["-map", "[v]", "-map", "1:a"]
    cmd += maps + [
        "-t",
        f"{target:.3f}",
        "-r",
        str(fps),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ar",
        "44100",
        "-ac",
        "2",
        str(out),
    ]
    _run(cmd)


def narrate(cue_path: Path, out_path: Path, *, base_url: str, profile_id: str, language: str, use_tts: bool) -> None:
    sheet = json.loads(cue_path.read_text())
    if "video" not in sheet:
        sys.exit("error: cue sheet is missing the required 'video' field.")
    video = (cue_path.parent / sheet["video"]).resolve()
    if not video.exists():
        sys.exit(f"error: video not found: {video}")
    try:
        fps = int(sheet.get("fps", 15))
    except (TypeError, ValueError):
        sys.exit("error: cue sheet 'fps' must be a positive integer.")
    if fps <= 0:
        sys.exit("error: cue sheet 'fps' must be a positive integer.")
    try:
        cues = sorted(sheet.get("cues", []), key=lambda c: float(c["t"]))
    except (KeyError, TypeError, ValueError):
        sys.exit("error: every cue needs a numeric 't' (start time in seconds).")
    if not cues:
        sys.exit("error: cue sheet has no cues.")

    _require("ffmpeg")
    _require("ffprobe")

    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        src = normalize_source(video, fps, work)
        vdur = _duration(src, strict=True)

        # segment boundaries: each cue starts a segment; a leading silent hold if t0>0
        starts = [float(c["t"]) for c in cues]
        if starts[0] < 0:
            sys.exit("error: cue timestamps must be non-negative.")
        if any(b <= a for a, b in zip(starts, starts[1:])):
            sys.exit("error: cue timestamps must be strictly increasing.")
        if vdur > 0 and starts[-1] >= vdur:
            sys.exit(f"error: last cue starts at {starts[-1]:.3f}s, beyond video duration {vdur:.3f}s.")
        if starts[0] > 0.05:
            cues = [{"t": 0.0, "text": ""}] + cues
            starts = [0.0] + starts
        bounds = starts + [vdur]

        segments: list[Path] = []
        srt_lines: list[str] = []
        final_t = 0.0
        for i, cue in enumerate(cues):
            t0, t1 = bounds[i], bounds[i + 1]
            text = (cue.get("text") or "").strip()
            audio: Path | None = None
            la = 0.0
            if text and use_tts:
                wav = work / f"cue_{i:03d}.wav"
                print(f"[tts] cue {i}: {text[:70]}")
                if synth(text, wav, base_url, profile_id, language):
                    audio, la = wav, _duration(wav)
            target = max(t1 - t0, la, MIN_SEGMENT_S)

            seg = work / f"seg_{i:03d}.mp4"
            build_segment(src, t0, t1, audio, target, fps, seg)
            segments.append(seg)

            if text:
                srt_lines.append(
                    f"{len(srt_lines) + 1}\n{_srt_ts(final_t)} --> {_srt_ts(final_t + (la or target))}\n{text}\n"
                )
            final_t += target

        # concat (identical codec params → stream copy)
        listing = work / "concat.txt"
        listing.write_text("".join(f"file '{s}'\n" for s in segments))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        _run(
            [
                "ffmpeg",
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

        srt_out = out_path.with_suffix(".srt")
        srt_out.write_text("\n".join(srt_lines))
        print(f"\n✓ narrated video: {out_path}  ({_duration(out_path):.1f}s)")
        print(f"✓ synced captions: {srt_out}")
        if not use_tts:
            print("  (no TTS — video is paced for narration; add voice-over from the SRT)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build a narrated, synced demo video from a cue sheet.")
    ap.add_argument("cues", nargs="?", help="cue-sheet JSON (see module docstring)")
    ap.add_argument("-o", "--output", help="output MP4 path (default: <cues>_narrated.mp4)")
    ap.add_argument("--voicebox", default=DEFAULT_VOICEBOX, help=f"Voicebox base URL (default {DEFAULT_VOICEBOX})")
    ap.add_argument("--profile", default="", help="Voicebox voice profile id")
    ap.add_argument("--language", default="en", help="language code (default en)")
    ap.add_argument("--no-tts", action="store_true", help="skip TTS; emit a paced silent MP4 + SRT")
    ap.add_argument("--list-voices", action="store_true", help="print Voicebox voice profiles and exit")
    args = ap.parse_args()

    if args.list_voices:
        list_voices(args.voicebox)
        return
    if not args.cues:
        ap.error("cue-sheet JSON is required (or use --list-voices)")

    cue_path = Path(args.cues).resolve()
    out_path = Path(args.output).resolve() if args.output else cue_path.with_name(cue_path.stem + "_narrated.mp4")
    use_tts = not args.no_tts and bool(args.profile)
    if not args.no_tts and not args.profile:
        print("note: no --profile given; running --no-tts (paced silent video + SRT).", file=sys.stderr)
    narrate(
        cue_path, out_path, base_url=args.voicebox, profile_id=args.profile, language=args.language, use_tts=use_tts
    )


if __name__ == "__main__":
    main()
