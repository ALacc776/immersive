"""Backend skeleton — the first vertical slice of the conversation pipeline.

Right now this does exactly one thing end to end: accept audio over a WebSocket
and send back a transcript. The remaining stages are stubbed and marked, and get
built once the spike tells us which STT and TTS providers actually work.

    uvicorn backend.main:app --reload --port 8000

Then check it's alive:

    curl localhost:8000/health
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "spike"))
from providers import STT_PROVIDERS, available  # noqa: E402

app = FastAPI(title="immersive")

# Swapped for whatever wins the spike. Keeping it a single name here means the
# rest of the pipeline never learns which vendor it's talking to.
DEFAULT_STT = "gpt-4o-transcribe"


@app.get("/health")
def health() -> dict:
    return {"ok": True, "stt_available": sorted(available(STT_PROVIDERS))}


@app.websocket("/ws/session")
async def session(ws: WebSocket) -> None:
    """One conversation.

    Protocol, deliberately dumb for now:
      client -> binary frames   raw 16kHz mono PCM WAV bytes, one full utterance
      client -> {"type":"end"}  hang up
      server -> {"type":"transcript", "text": ..., "latency_ms": ...}
    """
    await ws.accept()
    providers = available(STT_PROVIDERS)
    stt_name = DEFAULT_STT if DEFAULT_STT in providers else next(iter(providers), None)

    if stt_name is None:
        await ws.send_json({"type": "error", "message": "no STT provider configured"})
        await ws.close()
        return

    stt = providers[stt_name]
    await ws.send_json({"type": "ready", "stt": stt_name})

    try:
        while True:
            message = await ws.receive()

            if "text" in message:
                if json.loads(message["text"]).get("type") == "end":
                    break
                continue

            audio: bytes = message["bytes"]
            started = time.perf_counter()

            # --- stage 1: speech to text -------------------------------------
            with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
                tmp.write(audio)
                tmp.flush()
                text = stt(Path(tmp.name))

            # --- stage 2: code-switch tagger ---------------------------------
            # TODO: word-level language ID -> 我想買一張 <en>train ticket</en>
            # This is the project. Everything else is plumbing around it.

            # --- stage 3: LLM with scenario state ----------------------------
            # TODO: conversation state machine + in-character repair on <en> spans

            # --- stage 4: streaming TTS --------------------------------------
            # TODO: stream audio back sentence by sentence, don't wait for the
            # full reply — this is most of the perceived latency win.

            await ws.send_json(
                {
                    "type": "transcript",
                    "text": text,
                    "latency_ms": round((time.perf_counter() - started) * 1000),
                }
            )

    except WebSocketDisconnect:
        pass
