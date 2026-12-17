"""Compare free voice models by ear and by speed.

    python bench_voices.py            # all candidates
    python bench_voices.py pocket     # only names containing "pocket"

Each voice says the same lines. Clips go to voices/<name>.wav (listen and compare); timings to
voices/results.json. For a live conversation a voice must make speech faster than it plays
(speed > 1x) and start fast: Lyra speaks one short clause at a time, so "short clause" is the
time you wait before the first word.
"""

import gc
import json
import os
import socket
import sys
import time

# This network's IPv6 route to Hugging Face hangs forever on connect, so downloads use IPv4 only.
_getaddrinfo = socket.getaddrinfo
socket.getaddrinfo = lambda host, *a, **k: [r for r in _getaddrinfo(host, *a, **k) if r[0] == socket.AF_INET] or _getaddrinfo(host, *a, **k)

import numpy as np
import soundfile as sf

LINES = [
    "Oh wow, really? That's amazing news, Sam! Honestly, I didn't see that coming.",
    "Hmm, I'm not sure. What do you think?",
    "Aw, that sounds rough. Do you want to talk about it?",
]
SHORT = "Hmm, good question."

# (name, repo, generate() keyword arguments)
CANDIDATES = [
    ("kokoro_heart (current)", "mlx-community/Kokoro-82M-bf16", dict(voice="af_heart", lang_code="a")),
    ("kokoro_bella", "mlx-community/Kokoro-82M-bf16", dict(voice="af_bella", lang_code="a")),
    ("kokoro_michael (male)", "mlx-community/Kokoro-82M-bf16", dict(voice="am_michael", lang_code="a")),
    ("pocket_alba", "mlx-community/pocket-tts", dict(voice="alba")),
    ("pocket_marius (male)", "mlx-community/pocket-tts", dict(voice="marius")),
    ("chatterbox_turbo", "mlx-community/chatterbox-turbo-8bit", dict()),
    ("qwen3_tts", "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit", dict(voice="")),
    ("sesame_csm", "mlx-community/csm-1b-8bit", dict(voice="conversational_a")),
]


def synth(model, text: str, kw: dict) -> tuple[np.ndarray, int]:
    parts, sr = [], 24000
    for r in model.generate(text=text, verbose=False, **kw):
        parts.append(np.asarray(r.audio, dtype=np.float32).reshape(-1))
        sr = getattr(r, "sample_rate", sr) or sr
    return (np.concatenate(parts) if parts else np.zeros(0, np.float32)), sr


def main() -> None:
    from mlx_audio.tts.utils import load_model

    os.makedirs("voices", exist_ok=True)
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    out_path = "voices/results.json"
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for name, repo, kw in CANDIDATES:
        if only not in name or ("error" not in results.get(name, {"error": 1}) and only == ""):
            continue  # filtered out, or already measured
        print(f"\n== {name}  ({repo})", flush=True)
        try:
            t = time.perf_counter()
            model = load_model(repo)
            load_s = time.perf_counter() - t
            if "voice" in kw and kw["voice"] == "" and hasattr(model, "get_supported_speakers"):
                speakers = model.get_supported_speakers()
                print(f"   speakers: {speakers}")
                kw = dict(kw, voice=next((s for s in speakers if s.lower() in ("vivian", "serena", "ryan", "aiden")), speakers[0]))
            synth(model, "Warm up.", kw)
            t = time.perf_counter()
            synth(model, SHORT, kw)
            short_ms = (time.perf_counter() - t) * 1000
            clips, gen_s, audio_s, sr = [], 0.0, 0.0, 24000
            for line in LINES:
                t = time.perf_counter()
                a, sr = synth(model, line, kw)
                gen_s += time.perf_counter() - t
                audio_s += a.size / sr
                clips += [a, np.zeros(int(sr * 0.6), np.float32)]
            path = f"voices/{name.split(' ')[0]}.wav"
            sf.write(path, np.concatenate(clips), sr)
            results[name] = dict(repo=repo, voice=kw.get("voice", ""), load_s=round(load_s, 1),
                                 short_clause_ms=round(short_ms), speed_x=round(audio_s / gen_s, 2), file=path)
            print(f"   short clause {short_ms:.0f} ms | speed {audio_s / gen_s:.2f}x real time | {path}", flush=True)
        except Exception as e:  # one broken model must not stop the comparison
            results[name] = dict(repo=repo, error=f"{type(e).__name__}: {e}"[:300])
            print(f"   FAILED: {results[name]['error']}", flush=True)
        finally:
            model = None
            gc.collect()
            try:
                import mlx.core as mx

                mx.clear_cache()
            except Exception:
                pass
        json.dump(results, open(out_path, "w"), indent=2)


if __name__ == "__main__":
    main()
