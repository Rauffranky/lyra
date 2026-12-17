"""Your voiceprint: so Lyra answers you, not the TV or other people in the room.

A small speaker-recognition model (SpeechBrain ECAPA-TDNN, VoxCeleb, 20M parameters, run with MLX)
turns any stretch of speech into 192 numbers that describe the voice, not the words. Your
voiceprint is the average of those numbers over your recordings. Each time someone speaks, Lyra
compares their voice with yours (cosine similarity, 1.0 = identical) and ignores the turn if it
isn't you. Everything runs and stays on this Mac (memory/voiceprint.npy).

    python voiceprint.py enroll --live   # talk for 45 s through Lyra's own mic path (best), then build
    python voiceprint.py enroll          # rebuild from what's in samples/
    python voiceprint.py add-ignored     # Lyra ignored you? Review the clips she ignored, add yours
    python voiceprint.py test            # how well it separates you from other voices

Enroll through the live path: Lyra hears you after echo cancelling and noise suppression, which
change how a voice looks to the model. Clean recordings alone (record_samples.py) scored as low as
0.09 live, so recordings made with --live count for most of the voiceprint.
"""

from __future__ import annotations

import glob
import json
import os
import socket
import sys
import time

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
PRINT_PATH = os.path.join(HERE, "memory", "voiceprint.npy")
IGNORED = os.path.join(HERE, "memory", "ignored")  # the last clips Lyra ignored, to review
SAMPLES = os.path.join(HERE, "samples")
LIVE_WEIGHT = 0.7  # share of the voiceprint from live-path recordings, when there are any
REPO = "aufklarer/SpeechBrain-ECAPA-VoxCeleb-20M-MLX"
SR = 16_000

# Thresholds from tests (18 Dec 2026), on clips run through the live mic path (echo cancelling and
# noise suppression), with and without fan noise added:
#   you, full sentences: 0.43-0.9      other voices (7 macOS, 7 AI, a LibriSpeech reader): 0.26 or less
#   you, 1-second clips: 90% >= 0.17-0.38 (noisy-clean)    other voices, 1-second clips: 0.30 or less
# Live, recordings made with --live raise your scores further.
MATCH = 0.35
MATCH_SHORT = 0.28
SHORT_S = 1.5


def _ipv4_only() -> None:
    """This network's IPv6 route to Hugging Face hangs on connect: download over IPv4."""
    os.environ["HF_HUB_DISABLE_XET"] = "1"  # the Xet downloader ignores this fix and hangs
    real = socket.getaddrinfo
    socket.getaddrinfo = lambda h, *a, **k: [r for r in real(h, *a, **k) if r[0] == socket.AF_INET] or real(h, *a, **k)


class Voiceprint:
    def __init__(self) -> None:
        from mlx_audio.codec.models.ecapa_tdnn.speaker import EcapaSpeakerEmbeddingExtractor

        try:
            self.model = EcapaSpeakerEmbeddingExtractor.from_pretrained(REPO)
        except Exception:
            _ipv4_only()
            os.environ.pop("HF_HUB_OFFLINE", None)
            self.model = EcapaSpeakerEmbeddingExtractor.from_pretrained(REPO)
        self.print = np.load(PRINT_PATH) if os.path.exists(PRINT_PATH) else None

    @property
    def enrolled(self) -> bool:
        return self.print is not None

    def embed(self, audio: np.ndarray) -> np.ndarray:
        import mlx.core as mx

        # The whole clip, untrimmed: trimming quiet parts cost up to 0.2 of your score in tests.
        e = np.asarray(self.model.encode(mx.array(np.asarray(audio, dtype=np.float32)), SR), dtype=np.float32).reshape(-1)
        return e / (np.linalg.norm(e) + 1e-9)

    def score(self, audio: np.ndarray) -> float:
        """Similarity of this speech to your voice: about 0.5-0.9 for you, near 0 for others."""
        return float(self.embed(audio) @ self.print)

    def is_you(self, audio: np.ndarray) -> tuple[bool, float]:
        if self.print is None:
            return True, 1.0  # not set up: answer everyone
        s = self.score(audio)
        speech_s = _speech_only(audio).size / SR
        return s >= (MATCH if speech_s >= SHORT_S else MATCH_SHORT), s

    def enroll(self, clean: list[np.ndarray], live: list[np.ndarray]) -> int:
        """Average the voice of every 3-second piece; live-path pieces count for LIVE_WEIGHT."""
        groups = [[self.embed(c) for a in clips for c in _pieces(a)] for clips in (clean, live)]
        means = [np.mean(g, axis=0) / np.linalg.norm(np.mean(g, axis=0)) if g else None for g in groups]
        if means[0] is None and means[1] is None:
            raise SystemExit("No recordings of you yet: run python voiceprint.py enroll --live")
        if means[1] is None or means[0] is None:
            p = means[1] if means[0] is None else means[0]
        else:
            # Live pieces earn their full weight from 10 pieces (~30 s of clear speech) up: a quiet
            # recording with only a few usable seconds shouldn't outweigh good clean ones.
            w = LIVE_WEIGHT * min(1.0, len(groups[1]) / 10)
            p = (1 - w) * means[0] + w * means[1]
        self.print = p / np.linalg.norm(p)
        os.makedirs(os.path.dirname(PRINT_PATH), exist_ok=True)
        np.save(PRINT_PATH, self.print)
        return sum(len(g) for g in groups)

    def save_ignored(self, audio: np.ndarray, text: str, score: float, keep: int = 30) -> None:
        """Keep the clips Lyra ignored (on this Mac only), so `add-ignored` can add yours."""
        os.makedirs(IGNORED, exist_ok=True)
        stem = os.path.join(IGNORED, time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}")
        sf.write(stem + ".wav", np.asarray(audio, dtype=np.float32), SR, subtype="PCM_16")
        json.dump({"text": text, "score": round(score, 2)}, open(stem + ".json", "w"), ensure_ascii=False)
        for old in sorted(glob.glob(os.path.join(IGNORED, "*.wav")))[:-keep]:
            for f in (old, old[:-4] + ".json"):
                if os.path.exists(f):
                    os.remove(f)


def _speech_only(audio: np.ndarray, block: int = 480) -> np.ndarray:
    """Drop silent stretches (anything near the room's noise floor). Used to measure how much
    speech a clip has and to cut long recordings into pieces, not before embedding."""
    a = np.asarray(audio, dtype=np.float32).reshape(-1)
    n = a.size // block
    if n < 4:
        return a
    frames = a[: n * block].reshape(n, block)
    level = np.sqrt((frames**2).mean(axis=1))
    keep = level > max(0.002, np.percentile(level, 10) * 3)
    return frames[keep].reshape(-1) if keep.sum() >= 4 else a


def _pieces(audio: np.ndarray, seconds: float = 3.0) -> list[np.ndarray]:
    """Speech cut into ~3 s pieces, so a long recording counts as many samples, not one."""
    sp = _speech_only(audio)
    n = int(seconds * SR)
    if sp.size < n * 1.5:
        return [sp] if sp.size >= SR else []
    return [sp[i:i + n] for i in range(0, sp.size - n // 2, n)]


def _load(path: str) -> np.ndarray:
    a, sr = sf.read(path, dtype="float32", always_2d=True)
    a = a.mean(axis=1)
    if sr != SR:
        from scipy.signal import resample_poly

        a = resample_poly(a, SR, sr).astype(np.float32)
    return a


def _record_live(seconds: int = 45) -> str:
    """Record you through Lyra's own audio path (echo cancelling + noise suppression)."""
    from audio_engine import AudioEngine

    engine = AudioEngine()
    try:
        time.sleep(1.0)
        while not engine.mic_q.empty():
            engine.mic_q.get()  # drop the start-up second
        print(f"\nTalk for {seconds} seconds, the way you talk to Lyra: in English AND in Urdu, sitting where"
              " you usually sit. Anything is fine (your day, your work). Starting now...", flush=True)
        parts, got, mark = [], 0, 15
        while got < seconds * SR:
            x = engine.mic_q.get()
            parts.append(x)
            got += x.size
            if got >= mark * SR and mark < seconds:
                print(f"  {seconds - mark} s left...", flush=True)
                mark += 15
    finally:
        engine.close()
    a = np.concatenate(parts)
    os.makedirs(SAMPLES, exist_ok=True)
    path = os.path.join(SAMPLES, f"live_{len(glob.glob(os.path.join(SAMPLES, 'live_*.wav'))) + 1:02d}.wav")
    sf.write(path, a, SR, subtype="PCM_16")
    print(f"Done. Saved {os.path.relpath(path, HERE)}", flush=True)
    return path


def _recordings() -> tuple[list[str], list[str]]:
    """(clean recordings from record_samples.py, recordings made through the live path)"""
    files = sorted(glob.glob(os.path.join(SAMPLES, "*.wav")))
    live = [f for f in files if os.path.basename(f).startswith("live_")]
    return [f for f in files if f not in live], live


def _build(vp: "Voiceprint") -> None:
    clean, live = _recordings()
    n = vp.enroll([_load(p) for p in clean], [_load(p) for p in live])
    print(f"Voiceprint saved: {n} pieces of your voice ({len(clean)} clean recordings,"
          f" {len(live)} live ones). Restart Lyra to use it.")
    live_pieces = sum(len(_pieces(_load(p))) for p in live)
    if live and live_pieces < 10:
        print(f"Only {live_pieces * 3} s of clear speech in the live recordings (want 30 s or more)."
              " Talk a little louder or closer, or turn up the mic (System Settings > Sound > Input),"
              " and run enroll --live again.")


def _add_ignored(vp: "Voiceprint") -> None:
    clips = sorted(glob.glob(os.path.join(IGNORED, "*.wav")))
    if not clips:
        print("Lyra hasn't ignored anything yet.")
        return
    print("Clips Lyra ignored as 'not your voice'. Answer y for the ones that were YOU, n for others"
          " (TV, other people), Enter to skip.\n")
    added = 0
    for c in clips:
        info = json.load(open(c[:-4] + ".json")) if os.path.exists(c[:-4] + ".json") else {}
        ans = input(f'  "{info.get("text", "?")}" (match {info.get("score", 0):.2f})  you? [y/n] ').strip().lower()
        if ans == "y":
            n = len(glob.glob(os.path.join(SAMPLES, "live_*.wav"))) + 1
            os.replace(c, os.path.join(SAMPLES, f"live_{n:02d}_turn.wav"))
            added += 1
        elif ans == "n":
            os.remove(c)
        if ans in ("y", "n") and os.path.exists(c[:-4] + ".json"):
            os.remove(c[:-4] + ".json")
    if added:
        _build(vp)
    else:
        print("Nothing added.")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "test"
    vp = Voiceprint()
    if cmd == "enroll":
        if "--live" in sys.argv:
            _record_live()
        _build(vp)
        return
    if cmd == "add-ignored":
        _add_ignored(vp)
        return
    # test: each recording against a voiceprint built without it, then other voices
    clean, live = _recordings()
    for name, files in (("clean recordings", clean), ("live recordings", live)):
        embs = [vp.embed(c) for f in files for c in _pieces(_load(f))]
        if len(embs) < 2:
            continue
        you = []
        for i in range(len(embs)):
            p = np.mean([e for j, e in enumerate(embs) if j != i], axis=0)
            you.append(float(embs[i] @ (p / np.linalg.norm(p))))
        print(f"you, {name}: min {min(you):.2f}  median {np.median(you):.2f}  ({len(you)} pieces)")
    if vp.print is not None:
        if live:
            s = [vp.score(c) for f in live for c in _pieces(_load(f))]
            print(f"your live pieces vs the saved voiceprint: min {min(s):.2f}  median {np.median(s):.2f}"
                  f"  (needs {MATCH})")
        for p in sorted(glob.glob(os.path.join(HERE, "voices", "*.wav"))):
            print(f"  other voice {os.path.basename(p):24s} {vp.score(_load(p)):.2f}")


if __name__ == "__main__":
    main()
