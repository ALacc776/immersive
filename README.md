# immersive

An iOS app for practicing **spoken** Cantonese with an AI that leads the conversation.

> **Status: week 1.** The evaluation harness runs; the app doesn't exist yet.
> Sections below are updated as pieces actually land.

## Why

Plenty of language apps teach reading and vocabulary. Very few let you just *talk*, and the
ones that do expect you to lead the conversation — which is the one thing a beginner can't do.
Duolingo has no Cantonese course for English speakers at all.

This is built for heritage speakers: people who grew up around Cantonese, understand some of
it, and can't produce it under pressure.

## The core idea

The AI opens the conversation and drives it, playing a role — someone you've just met, a
person at a university, a server at a restaurant. You reply out loud.

When you get stuck, you say the word **in English, mid-sentence**. The AI stays in character,
supplies the Cantonese naturally, and the conversation keeps moving. Every word you got stuck
on is logged for review at the end of the session.

Audio-first by design: no text on screen during normal flow, with a tap to reveal Jyutping and
English when you need it.

## Architecture

A cascaded pipeline rather than an off-the-shelf speech-to-speech model. Speech-to-speech is
faster and easier, but it's a black box — you can't inspect the transcript, so you can't
detect code-switching, which is the entire point of this project.

```
iPhone (Swift/SwiftUI)             Backend (Python)
──────────────────────             ────────────────
mic → VAD → chunks    ──ws──→   STT (word-level timestamps)
                                        ↓
                                CODE-SWITCH TAGGER
                                        ↓
                                我想買一張 <en>train ticket</en>
                                        ↓
                                LLM (scenario state + tagged input)
                                        ↓
speaker ← stream      ←──ws──   TTS (Cantonese, streaming)
                                        ↓
                                log stuck word → review deck
```

Tagging the English span *before* the LLM sees it keeps the model's job trivial and isolates
the hard problem in one component that can be tested on its own.

## Why code-switch detection is the hard part

Cantonese ASR is weak relative to Mandarin, and degrades further on learner speech. The
failure mode that matters isn't ordinary transcription error — it's that a model forced to
Chinese output will **transliterate** English into Chinese characters rather than emit Latin
script. Say "library" and get back 賴布拉利. The word is destroyed, and the repair feature
dies with it.

So detection can't just scan for Latin characters, and `span_survival` is tracked as a
first-class metric from day one.

## Metrics

Measured by `spike/stt_compare.py` against a hand-recorded set of accented, code-switched
utterances — not the fluent studio speech that published Cantonese ASR benchmarks use.

| metric | what it means |
| --- | --- |
| `cer_control` | character error rate on pure Cantonese — the baseline quality number |
| `cer_codeswitch` | CER on mixed utterances — how much code-switching costs |
| `span_survival` | % of spoken English words that came back as readable Latin text |
| `false_latin_rate` | % of pure-Cantonese utterances where Latin was hallucinated (false triggers) |
| `latency_mean_s` | per-stage timing, for the p95 time-to-first-audio budget |

## Getting started

Requires Python 3.11+ and a microphone.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then add your keys
```

Run the week-1 spike:

```bash
python spike/record.py        # record the eval set in your own voice
python spike/stt_compare.py   # score every STT provider, print the table
python spike/tts_compare.py --play   # listen to the Cantonese voices
```

Backend skeleton (transcript only so far):

```bash
uvicorn backend.main:app --reload --port 8000
```

## Layout

```
data/eval/prompts.jsonl   ground-truth eval set (24 utterances, 16 code-switched + 8 control)
data/audio/               your recordings — gitignored, they're your voice
spike/providers.py        STT/TTS adapters behind one uniform interface
spike/record.py           record the eval set
spike/stt_compare.py      score providers, emit the metrics table
spike/tts_compare.py      generate voice samples to listen to
backend/main.py           FastAPI + WebSocket skeleton
```

## Roadmap

- [x] Eval set and scoring harness
- [ ] **Spike** — pick STT and TTS based on measured numbers, not vendor claims
- [ ] Expand eval set to ~100 utterances
- [ ] End-to-end voice loop, one scenario (cha chaan teng)
- [ ] Code-switch tagger + in-character repair
- [ ] iOS client with barge-in
- [ ] End-of-session review deck
