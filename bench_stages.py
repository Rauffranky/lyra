"""Time each stage on its own to find where the lag is.

    python bench_stages.py stt   # compare Whisper models and settings (speed + accuracy)
    python bench_stages.py tts   # Kokoro time for short and long clauses
"""

import re
import statistics
import sys
import time

import numpy as np

from lyra_loop import TEST_LINES, KokoroTTS, synth_question

STT_CONFIGS = [
    ("large-v3-turbo (current)", "mlx-community/whisper-large-v3-turbo", {}),
    ("large-v3-turbo, fast settings", "mlx-community/whisper-large-v3-turbo", "fast"),
    ("small.en, fast settings", "mlx-community/whisper-small.en-mlx", "fast"),
    ("base.en, fast settings", "mlx-community/whisper-base.en-mlx", "fast"),
]
FAST = dict(temperature=0.0, condition_on_previous_text=False, without_timestamps=True)


def norm(s: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]", " ", s.lower()).split()


def word_errors(ref: str, hyp: str) -> int:
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[-1]


def bench_stt() -> None:
    import mlx_whisper

    clips = [(line, synth_question(line)) for line in TEST_LINES]
    words = sum(len(norm(l)) for l in TEST_LINES)
    print(f"{'config':32s} {'median ms':>10s} {'worst ms':>9s} {'word errors':>12s}")
    for name, repo, opts in STT_CONFIGS:
        kw = dict(path_or_hf_repo=repo, language="en", fp16=True) | (FAST if opts == "fast" else {})
        mlx_whisper.transcribe(clips[0][1], **kw)  # warm
        times, errs = [], 0
        for ref, audio in clips:
            t = time.perf_counter()
            text = mlx_whisper.transcribe(audio, **kw)["text"]
            times.append((time.perf_counter() - t) * 1000)
            errs += word_errors(ref, text)
        print(f"{name:32s} {statistics.median(times):10.0f} {max(times):9.0f} {errs:>5d} / {words}")


def bench_tts() -> None:
    tts = KokoroTTS()
    tts("Warm up.")
    for text in ["Oh!", "Hmm,", "That's amazing news!", "I think guitar might be easier to start with, honestly."]:
        times = []
        for _ in range(3):
            t = time.perf_counter()
            audio = tts(text)
            times.append((time.perf_counter() - t) * 1000)
        print(f"{statistics.median(times):6.0f} ms  for {len(audio) / 24000:4.1f} s of audio  | {text}")


if __name__ == "__main__":
    if sys.argv[1] != "samples":
        {"stt": bench_stt, "tts": bench_tts}[sys.argv[1]]()


def bench_samples() -> None:
    """Speech-to-text on YOUR recordings (samples/, made with record_samples.py)."""
    import json

    import mlx_whisper
    import soundfile as sf

    refs = json.load(open("samples/refs.json"))
    clips = [(text, sf.read(f"samples/{name}", dtype="float32")[0]) for name, text in refs.items()]
    words = sum(len(norm(t)) for t in refs.values())
    configs = [
        ("small.en (current)", "mlx-community/whisper-small.en-mlx"),
        ("medium.en", "mlx-community/whisper-medium.en-mlx"),
        ("distil-large-v3", "mlx-community/distil-whisper-large-v3"),
        ("large-v3-turbo", "mlx-community/whisper-large-v3-turbo"),
    ]
    print(f"{len(clips)} recordings, {words} words\n")
    print(f"{'model':22s} {'median ms':>9s} {'worst ms':>9s} {'word errors':>12s}  mistakes")
    for name, repo in configs:
        kw = dict(path_or_hf_repo=repo, language="en", fp16=True) | FAST
        try:
            mlx_whisper.transcribe(clips[0][1], **kw)  # warm
        except Exception as e:  # model missing or failed to load
            print(f"{name:22s} skipped ({e.__class__.__name__})")
            continue
        times, errs, bad = [], 0, []
        for ref, audio in clips:
            t = time.perf_counter()
            hyp = mlx_whisper.transcribe(audio, **kw)["text"].strip()
            times.append((time.perf_counter() - t) * 1000)
            e = word_errors(ref, hyp)
            errs += e
            if e:
                bad.append(hyp)
        print(f"{name:22s} {statistics.median(times):9.0f} {max(times):9.0f} {errs:>5d} / {words} ({100 * errs / words:4.1f}%)")
        for b in bad:
            print(f"{'':48s}- {b}")


if __name__ == "__main__" and sys.argv[1] == "samples":
    bench_samples()
