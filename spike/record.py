"""Record the evaluation set in your own voice.

This is the point of the whole spike: published Cantonese ASR benchmarks are run
on native, fluent, studio-quality speech. You are none of those things, and
neither are your users. The only number that matters is how these models do on
*your* accent, hesitations, and phone mic.

    python spike/record.py              # record anything not yet done
    python spike/record.py --force      # re-record everything
    python spike/record.py --only cs014 # redo a single utterance

macOS will ask for microphone permission on first run. If it never asks and you
get silence, grant it manually under System Settings -> Privacy & Security.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

SAMPLE_RATE = 16_000  # what every STT API wants; resampling later only loses quality

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = ROOT / "data" / "eval" / "prompts.jsonl"
AUDIO_DIR = ROOT / "data" / "audio"


def load_prompts() -> list[dict]:
    with open(PROMPTS, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def record_until_enter() -> np.ndarray | None:
    """Capture from the default input device until the user presses Enter."""
    frames: list[np.ndarray] = []

    def callback(indata, _frames, _time, status):
        if status:
            print(f"  (audio warning: {status})", file=sys.stderr)
        frames.append(indata.copy())

    with sd.InputStream(
        samplerate=SAMPLE_RATE, channels=1, dtype="int16", callback=callback
    ):
        input()

    if not frames:
        return None
    return np.concatenate(frames, axis=0)


def peak_level(audio: np.ndarray) -> float:
    """Fraction of full scale, so we can warn about clipping or a dead mic."""
    return float(np.abs(audio).max()) / 32768.0


def record_one(prompt: dict) -> bool:
    """Returns True if audio was saved, False if skipped."""
    print("\n" + "=" * 68)
    print(f"  [{prompt['id']}]  {prompt['text']}")
    if prompt.get("jyutping"):
        print(f"  jyutping : {prompt['jyutping']}")
    print(f"  meaning  : {prompt['gloss']}")
    if prompt["en_spans"]:
        print(f"  say in English: {', '.join(prompt['en_spans'])}")
    else:
        print("  (control — no English, say it entirely in Cantonese)")
    print("=" * 68)

    while True:
        input("  [Enter] to start recording... ")
        print("  ● recording — [Enter] to stop ", end="", flush=True)
        audio = record_until_enter()

        if audio is None or len(audio) < SAMPLE_RATE // 4:
            print("  Too short, try again.")
            continue

        peak = peak_level(audio)
        duration = len(audio) / SAMPLE_RATE
        print(f"  captured {duration:.1f}s, peak {peak:.0%}")
        if peak < 0.05:
            print("  ⚠ very quiet — check you're using the right mic")
        elif peak > 0.99:
            print("  ⚠ clipping — back off from the mic")

        sd.play(audio, SAMPLE_RATE)
        sd.wait()

        choice = input("  [Enter] keep · [r] redo · [s] skip: ").strip().lower()
        if choice == "r":
            continue
        if choice == "s":
            return False

        AUDIO_DIR.mkdir(parents=True, exist_ok=True)
        out = AUDIO_DIR / f"{prompt['id']}.wav"
        sf.write(out, audio, SAMPLE_RATE, subtype="PCM_16")
        print(f"  saved {out.relative_to(ROOT)}")
        return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="re-record existing files")
    ap.add_argument("--only", help="record a single prompt id")
    args = ap.parse_args()

    prompts = load_prompts()
    if args.only:
        prompts = [p for p in prompts if p["id"] == args.only]
        if not prompts:
            sys.exit(f"No prompt with id {args.only!r}")

    todo = [
        p
        for p in prompts
        if args.force or args.only or not (AUDIO_DIR / f"{p['id']}.wav").exists()
    ]

    if not todo:
        print(f"All {len(prompts)} prompts already recorded. Use --force to redo.")
        return

    print(f"\nRecording {len(todo)} of {len(prompts)} prompts.")
    print("Say each line naturally, at the speed you'd actually talk.")
    print("Don't over-enunciate — sloppy speech is what we're testing.\n")
    print("Ctrl-C to stop; progress is saved as you go.")

    saved = 0
    try:
        for p in todo:
            if record_one(p):
                saved += 1
    except KeyboardInterrupt:
        print("\n\nStopped.")

    done = sum(1 for p in prompts if (AUDIO_DIR / f"{p['id']}.wav").exists())
    print(f"\nSaved {saved} this session. {done}/{len(prompts)} total recorded.")
    if done == len(prompts):
        print("Full set recorded — run: python spike/stt_compare.py")


if __name__ == "__main__":
    main()
