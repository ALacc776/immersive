"""Score every STT provider against the recorded eval set.

Three numbers come out of this, and they are the numbers that decide the project:

  CER            Character error rate. Cantonese has no word boundaries, so
                 character-level error is the meaningful measure, not WER.

  SPAN SURVIVAL  Of the English words you spoke mid-sentence, how many came back
                 as readable Latin text? This is the one that matters most. A
                 model forced to Chinese will happily transliterate "library"
                 into 賴布拉利 — the word is gone, and the whole in-character
                 repair feature dies with it.

  FALSE LATIN    On control utterances containing no English at all, how often
                 does the model hallucinate Latin characters? Every one of these
                 would fire a spurious "you got stuck" event in the real app.

    python spike/stt_compare.py
    python spike/stt_compare.py --providers gpt-4o-transcribe,azure-zh-HK
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jiwer

from providers import STT_PROVIDERS, available

ROOT = Path(__file__).resolve().parent.parent
PROMPTS = ROOT / "data" / "eval" / "prompts.jsonl"
AUDIO_DIR = ROOT / "data" / "audio"
OUT_DIR = Path(__file__).resolve().parent / "out"


def normalize(s: str) -> str:
    """Strip punctuation, spaces and case; keep CJK, Latin letters and digits.

    `str.isalnum()` is True for CJK characters, so this collapses both scripts
    down to a comparable sequence.
    """
    return "".join(ch for ch in s.lower() if ch.isalnum())


def has_latin(s: str) -> bool:
    return any("a" <= ch <= "z" for ch in s.lower())


def load_prompts() -> list[dict]:
    with open(PROMPTS, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def score_provider(name: str, fn, prompts: list[dict]) -> dict:
    rows = []
    print(f"\n{name}")
    print("-" * 68)

    for p in prompts:
        wav = AUDIO_DIR / f"{p['id']}.wav"
        if not wav.exists():
            continue

        started = time.perf_counter()
        try:
            hyp = fn(wav)
            error = None
        except Exception as exc:  # a dead key shouldn't kill the whole run
            hyp, error = "", f"{type(exc).__name__}: {exc}"
        latency = time.perf_counter() - started

        ref_n, hyp_n = normalize(p["text"]), normalize(hyp)
        cer = jiwer.cer(ref_n, hyp_n) if ref_n else 0.0

        spans = p["en_spans"]
        survived = [s for s in spans if normalize(s) in hyp_n]

        rows.append(
            {
                "id": p["id"],
                "ref": p["text"],
                "hyp": hyp,
                "cer": cer,
                "latency_s": latency,
                "en_spans": spans,
                "spans_survived": survived,
                "false_latin": (not spans) and has_latin(hyp),
                "error": error,
            }
        )

        mark = "✗" if error else ("·" if not spans else f"{len(survived)}/{len(spans)}")
        print(f"  {p['id']}  cer {cer:5.1%}  {mark:>4}  {hyp[:40] or (error or '')}")

    return {"provider": name, "rows": rows, **summarize(rows)}


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if not r["error"]]
    if not ok:
        return {}

    cs = [r for r in ok if r["en_spans"]]
    ctrl = [r for r in ok if not r["en_spans"]]

    total_spans = sum(len(r["en_spans"]) for r in cs)
    kept_spans = sum(len(r["spans_survived"]) for r in cs)

    def mean(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    return {
        "cer_overall": mean([r["cer"] for r in ok]),
        "cer_control": mean([r["cer"] for r in ctrl]),
        "cer_codeswitch": mean([r["cer"] for r in cs]),
        "span_survival": (kept_spans / total_spans) if total_spans else float("nan"),
        "false_latin_rate": mean([1.0 if r["false_latin"] else 0.0 for r in ctrl]),
        "latency_mean_s": mean([r["latency_s"] for r in ok]),
        "n_scored": len(ok),
        "n_failed": len(rows) - len(ok),
    }


def print_table(results: list[dict]) -> None:
    print("\n" + "=" * 92)
    print("SUMMARY".center(92))
    print("=" * 92)
    hdr = (
        f"{'provider':<22}{'CER all':>9}{'CER ctrl':>10}{'CER c-s':>9}"
        f"{'span surv':>11}{'false lat':>11}{'latency':>10}"
    )
    print(hdr)
    print("-" * 92)
    for r in results:
        if "cer_overall" not in r:
            print(f"{r['provider']:<22}{'— all calls failed —':>70}")
            continue
        print(
            f"{r['provider']:<22}"
            f"{r['cer_overall']:>8.1%} "
            f"{r['cer_control']:>9.1%} "
            f"{r['cer_codeswitch']:>8.1%} "
            f"{r['span_survival']:>10.0%} "
            f"{r['false_latin_rate']:>10.0%} "
            f"{r['latency_mean_s']:>9.2f}s"
        )
    print("-" * 92)
    print("Lower CER is better. Higher span survival is better. Lower false Latin is better.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--providers", help="comma-separated subset to run")
    args = ap.parse_args()

    prompts = load_prompts()
    recorded = [p for p in prompts if (AUDIO_DIR / f"{p['id']}.wav").exists()]
    if not recorded:
        raise SystemExit("No recordings found. Run: python spike/record.py")

    print(f"Scoring {len(recorded)}/{len(prompts)} recorded utterances.")

    providers = available(STT_PROVIDERS)
    if args.providers:
        wanted = {n.strip() for n in args.providers.split(",")}
        providers = {n: f for n, f in providers.items() if n in wanted}

    skipped = set(STT_PROVIDERS) - set(providers)
    if skipped:
        print(f"Skipping (no credentials): {', '.join(sorted(skipped))}")
    if not providers:
        raise SystemExit("No providers available — fill in .env")

    results = [score_provider(n, f, recorded) for n, f in providers.items()]
    print_table(results)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "stt_results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nFull per-utterance detail: {out.relative_to(ROOT)}")
    print("Read the failures by hand. The interesting engineering is in *how* they fail.")


if __name__ == "__main__":
    main()
