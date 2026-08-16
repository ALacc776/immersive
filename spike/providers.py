"""STT and TTS provider adapters for the week-1 spike.

Every provider is a plain function with a uniform signature so the comparison
scripts can treat them interchangeably:

    stt(wav_path: Path) -> str
    tts(text: str, out_path: Path) -> None

Providers whose API keys are missing are skipped rather than raising, so you can
run the spike with whatever you've signed up for so far.
"""

from __future__ import annotations

import os
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
AZURE_SPEECH_KEY = os.getenv("AZURE_SPEECH_KEY")
AZURE_SPEECH_REGION = os.getenv("AZURE_SPEECH_REGION", "eastasia")

# Whisper tends to emit Simplified Chinese and Mandarin phrasing. Seeding it with
# colloquial Traditional-character Cantonese biases the decoder toward the script
# and register we actually want. This is a real, measurable lever — the spike
# reports scores with and without it.
CANTONESE_PROMPT = "以下係香港廣東話口語對話，用繁體字。唔該、係咪、點樣、而家、嘅、咗、喺。"


# --------------------------------------------------------------------------
# STT
# --------------------------------------------------------------------------

def _openai_client():
    from openai import OpenAI

    return OpenAI(api_key=OPENAI_API_KEY)


def stt_gpt4o_transcribe(wav_path: Path) -> str:
    """Newer OpenAI transcription model. Best zero-shot Cantonese of the hosted options."""
    client = _openai_client()
    with open(wav_path, "rb") as f:
        resp = client.audio.transcriptions.create(
            model="gpt-4o-transcribe",
            file=f,
            language="zh",
            prompt=CANTONESE_PROMPT,
        )
    return resp.text.strip()


def stt_whisper1(wav_path: Path) -> str:
    """whisper-1 is large-v2, which has no dedicated Cantonese token — only `zh`.

    Included as the baseline everyone reaches for first, precisely so the
    writeup can show why it isn't good enough.
    """
    client = _openai_client()
    with open(wav_path, "rb") as f:
        resp = client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
            language="zh",
            prompt=CANTONESE_PROMPT,
        )
    return resp.text.strip()


def stt_whisper1_noprompt(wav_path: Path) -> str:
    """Same model, no biasing prompt. Isolates how much the prompt is worth."""
    client = _openai_client()
    with open(wav_path, "rb") as f:
        resp = client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
            language="zh",
        )
    return resp.text.strip()


def stt_azure(wav_path: Path) -> str:
    """Azure Speech, `zh-HK` (Cantonese, Traditional, Hong Kong).

    Note the locale: `yue-CN` is mainland Cantonese and will give you the wrong
    register and Simplified output.
    """
    url = (
        f"https://{AZURE_SPEECH_REGION}.stt.speech.microsoft.com"
        "/speech/recognition/conversation/cognitiveservices/v1"
    )
    with open(wav_path, "rb") as f:
        audio = f.read()

    resp = httpx.post(
        url,
        params={"language": "zh-HK", "format": "detailed"},
        headers={
            "Ocp-Apim-Subscription-Key": AZURE_SPEECH_KEY,
            "Content-Type": "audio/wav; codecs=audio/pcm; samplerate=16000",
            "Accept": "application/json",
        },
        content=audio,
        timeout=30.0,
    )
    resp.raise_for_status()
    data = resp.json()
    if data.get("RecognitionStatus") != "Success":
        return ""
    return data.get("DisplayText", "").strip()


STT_PROVIDERS = {
    "gpt-4o-transcribe": (stt_gpt4o_transcribe, lambda: bool(OPENAI_API_KEY)),
    "whisper-1": (stt_whisper1, lambda: bool(OPENAI_API_KEY)),
    "whisper-1-noprompt": (stt_whisper1_noprompt, lambda: bool(OPENAI_API_KEY)),
    "azure-zh-HK": (stt_azure, lambda: bool(AZURE_SPEECH_KEY)),
}


# --------------------------------------------------------------------------
# TTS
# --------------------------------------------------------------------------

# Azure's Cantonese neural voices. HiuMaan is the usual default; test them all,
# because "sounds like a Hong Kong person" is a judgement only your ear can make.
AZURE_VOICES = [
    "zh-HK-HiuMaanNeural",
    "zh-HK-WanLungNeural",
    "zh-HK-HiuGaaiNeural",
]


def tts_azure(text: str, out_path: Path, voice: str = "zh-HK-HiuMaanNeural") -> None:
    url = f"https://{AZURE_SPEECH_REGION}.tts.speech.microsoft.com/cognitiveservices/v1"
    ssml = (
        f"<speak version='1.0' xml:lang='zh-HK'>"
        f"<voice name='{voice}'>{text}</voice>"
        f"</speak>"
    )
    resp = httpx.post(
        url,
        headers={
            "Ocp-Apim-Subscription-Key": AZURE_SPEECH_KEY,
            "Content-Type": "application/ssml+xml",
            "X-Microsoft-OutputFormat": "riff-16khz-16bit-mono-pcm",
            "User-Agent": "immersive-spike",
        },
        content=ssml.encode("utf-8"),
        timeout=30.0,
    )
    resp.raise_for_status()
    out_path.write_bytes(resp.content)


def tts_openai(text: str, out_path: Path, voice: str = "nova") -> None:
    """OpenAI TTS has no Cantonese-specific voice. Expect a Mandarin-ish accent.

    Worth measuring anyway — if it's tolerable it's one less vendor to manage.
    """
    client = _openai_client()
    resp = client.audio.speech.create(
        model="gpt-4o-mini-tts",
        voice=voice,
        input=text,
        response_format="wav",
    )
    out_path.write_bytes(resp.content)


def available(providers: dict) -> dict:
    """Filter a provider dict down to the ones whose credentials are present."""
    return {name: fn for name, (fn, ok) in providers.items() if ok()}
