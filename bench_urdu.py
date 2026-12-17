"""Compare free voices for speaking Urdu, and Whisper for hearing it.

    python bench_urdu.py

Each voice says the same Urdu lines. Clips go to voices/urdu_<name>.wav. To check they are
understandable, Whisper large-v3-turbo transcribes each clip back (in Urdu) and we count word
errors against the original text (both turned into Urdu script first).
"""

import gc
import json
import os
import socket
import time

import numpy as np
import soundfile as sf

os.environ["HF_HUB_DISABLE_XET"] = "1"  # the Xet downloader bypasses the IPv4 fix below and hangs
_real = socket.getaddrinfo  # this network's IPv6 route to Hugging Face hangs: download over IPv4
socket.getaddrinfo = lambda h, *a, **k: [r for r in _real(h, *a, **k) if r[0] == socket.AF_INET] or _real(h, *a, **k)

URDU = [
    "السلام علیکم! آپ کیسے ہیں؟",
    "واہ، یہ تو بہت اچھی خبر ہے! مجھے بہت خوشی ہوئی۔",
    "ہمم، مجھے یقین نہیں ہے۔ آپ کا کیا خیال ہے؟",
]
# The same lines in Devanagari (Hindi script), for voices that speak Hindi: spoken Urdu and Hindi
# are nearly the same language.
DEVANAGARI = [
    "अस्सलाम अलैकुम! आप कैसे हैं?",
    "वाह, ये तो बहुत अच्छी ख़बर है! मुझे बहुत ख़ुशी हुई।",
    "हम्म, मुझे यक़ीन नहीं है। आप का क्या ख़याल है?",
]

CANDIDATES = [
    ("omnivoice", "mlx-community/OmniVoice-bf16", "urdu", dict(language="ur")),  # the 8-bit one doesn't load
    ("chatterbox_hindi", "mlx-community/Chatterbox-TTS-8bit", "devanagari", dict(lang_code="hi", ref_audio="voices/chatterbox_turbo.wav")),  # needs a sample voice
    ("kokoro_hindi_f", "mlx-community/Kokoro-82M-bf16", "devanagari", dict(voice="hf_alpha", lang_code="h")),
    ("kokoro_hindi_m", "mlx-community/Kokoro-82M-bf16", "devanagari", dict(voice="hm_omega", lang_code="h")),
]


def synth(model, text, kw):
    parts, sr = [], 24000
    for r in model.generate(text=text, verbose=False, **kw):
        parts.append(np.asarray(r.audio, dtype=np.float32).reshape(-1))
        sr = getattr(r, "sample_rate", sr) or sr
    return (np.concatenate(parts) if parts else np.zeros(0, np.float32)), sr


def main() -> None:
    from mlx_audio.tts.utils import load_model

    os.makedirs("voices", exist_ok=True)
    # ONLY=omnivoice python bench_urdu.py   reruns one voice and keeps the others' results
    only = os.environ.get("ONLY")
    out = json.load(open("voices/urdu_results.json")) if only and os.path.exists("voices/urdu_results.json") else {}
    for name, repo, script, kw in CANDIDATES:
        if only and name != only:
            continue
        lines = URDU if script == "urdu" else DEVANAGARI
        print(f"\n== {name} ({repo})", flush=True)
        try:
            t = time.perf_counter()
            model = load_model(repo)
            load_s = time.perf_counter() - t
            synth(model, lines[0], kw)  # warm
            clips, gen, dur, sr = [], 0.0, 0.0, 24000
            for line in lines:
                t = time.perf_counter()
                a, sr = synth(model, line, kw)
                gen += time.perf_counter() - t
                dur += a.size / sr
                clips += [a, np.zeros(int(sr * 0.6), np.float32)]
            path = f"voices/urdu_{name}.wav"
            sf.write(path, np.concatenate(clips), sr)
            out[name] = dict(repo=repo, load_s=round(load_s, 1), speed_x=round(dur / gen, 2),
                             first_line_ms=None, file=path)
            print(f"   speed {dur / gen:.2f}x real time | {path}", flush=True)
        except Exception as e:
            out[name] = dict(repo=repo, error=f"{type(e).__name__}: {e}"[:300])
            print(f"   FAILED: {out[name]['error']}", flush=True)
        finally:
            model = None
            gc.collect()
        json.dump(out, open("voices/urdu_results.json", "w"), indent=2, ensure_ascii=False)

    # Understandable? Transcribe each clip back with Whisper (multilingual) in Urdu.
    import mlx_whisper
    from scipy.signal import resample_poly

    ref = " ".join(URDU)
    for name, r in out.items():
        if "file" not in r or (only and name != only):
            continue
        a, sr = sf.read(r["file"], dtype="float32")
        a16 = resample_poly(a, 16000, sr).astype(np.float32)
        hyp = mlx_whisper.transcribe(a16, path_or_hf_repo="mlx-community/whisper-large-v3-turbo", language="ur",
                                     temperature=0.0, condition_on_previous_text=False)["text"].strip()
        r["heard_back"] = hyp
        r["word_errors"] = _wer(ref, hyp)
        print(f"{name:18s} heard back: {hyp}  ({r['word_errors']} word errors of {len(_words(ref))})")
    json.dump(out, open("voices/urdu_results.json", "w"), indent=2, ensure_ascii=False)


def _words(s: str) -> list[str]:
    import re

    return re.sub(r"[^\w\s]", " ", s).split()


def _wer(ref: str, hyp: str) -> int:
    r, h = _words(ref), _words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[-1]


if __name__ == "__main__":
    main()
