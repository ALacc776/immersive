"""Generate the same Cantonese lines through every TTS voice, then listen.

There is no metric here. Whether a voice sounds like a Hong Kong person or like
a Mandarin speaker reading Cantonese is a judgement only your ear can make, and
you grew up hearing the real thing — that's the one advantage you have over the
teams already shipping in this space. Use it.

The samples include an in-character repair line, because that's the utterance the
app will produce most often and the one that has to land naturally.

    python spike/tts_compare.py           # write wav files
    python spike/tts_compare.py --play    # write and play each one
"""

from __future__ import annotations

import argparse
from pathlib import Path

import soundfile as sf
import sounddevice as sd

from providers import (
    AZURE_SPEECH_KEY,
    AZURE_VOICES,
    OPENAI_API_KEY,
    tts_azure,
    tts_openai,
)

OUT_DIR = Path(__file__).resolve().parent / "out" / "tts"

SAMPLES = [
    ("greet", "你好呀！好耐冇見，你今日點呀？"),
    ("question", "咁你平時得閒嘅時候鍾意做啲乜嘢呀？"),
    # The repair move: supplying a word the learner reached for in English,
    # without dropping character. This has to sound like help, not correction.
    ("repair", "啊，你係咪想講「火車飛」呀？跟我講一次啦。"),
    ("scenario", "唔該，想食啲乜嘢呀？我哋today有奶油豬同埋菠蘿包。"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--play", action="store_true", help="play each sample after writing")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    jobs = []
    if AZURE_SPEECH_KEY:
        for voice in AZURE_VOICES:
            jobs.append((f"azure-{voice}", lambda t, p, v=voice: tts_azure(t, p, v)))
    else:
        print("Skipping Azure (no AZURE_SPEECH_KEY) — these are the voices to beat.")

    if OPENAI_API_KEY:
        jobs.append(("openai-nova", tts_openai))
    else:
        print("Skipping OpenAI (no OPENAI_API_KEY)")

    if not jobs:
        raise SystemExit("No TTS providers configured — fill in .env")

    for label, fn in jobs:
        print(f"\n{label}")
        for name, text in SAMPLES:
            out = OUT_DIR / f"{label}__{name}.wav"
            try:
                fn(text, out)
            except Exception as exc:
                print(f"  ✗ {name}: {type(exc).__name__}: {exc}")
                continue
            print(f"  ✓ {name}  {out.name}")
            if args.play:
                data, sr = sf.read(out)
                sd.play(data, sr)
                sd.wait()

    print(f"\nSamples in {OUT_DIR}")
    print("Listen to the 'repair' line first — that's the one users hear most.")


if __name__ == "__main__":
    main()
