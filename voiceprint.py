"""Your voiceprint: so Lyra answers you, not the TV or other people in the room.

A small speaker-recognition model (SpeechBrain ECAPA-TDNN, VoxCeleb, 20M parameters, run with MLX)
turns any stretch of speech into 192 numbers that describe the voice, not the words. Your
voiceprint is the average of those numbers over your recordings. Each time someone speaks, Lyra
compares their voice with yours (cosine similarity, 1.0 = identical) and ignores the turn if it
isn't you. Everything runs and stays on this Mac (memory/voiceprint.npy).

    python voiceprint.py enroll          # build it from samples/*.wav (record_samples.py made them)
    python voiceprint.py enroll --record # record 30 s of you talking now, add it, then build
    python voiceprint.py test            # how well it separates you from other voices
"""

from __future__ import annotations

import glob
import json
import os
import socket
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
PRINT_PATH = os.path.join(HERE, "memory", "voiceprint.npy")
REPO = "aufklarer/SpeechBrain-ECAPA-VoxCeleb-20M-MLX"
SR = 16_000

# Thresholds from tests (Dec 2026): your sentences scored 0.64-0.91 (also through the live mic's
# echo cancelling); 7 macOS voices, 7 AI voices and a LibriSpeech reader all scored 0.21 or less.
# Very short speech ("Yeah.") carries less voice: your 1-second clips scored 0.15-0.9 (91% >= 0.25),
# so short turns get a lower bar. A short word from someone else may still get through.
MATCH = 0.45
MATCH_SHORT = 0.25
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

        e = np.asarray(self.model.encode(mx.array(_speech_only(audio)), SR), dtype=np.float32).reshape(-1)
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

    def enroll(self, clips: list[np.ndarray]) -> None:
        embs = np.stack([self.embed(c) for c in clips])
        p = embs.mean(axis=0)
        self.print = p / np.linalg.norm(p)
        os.makedirs(os.path.dirname(PRINT_PATH), exist_ok=True)
        np.save(PRINT_PATH, self.print)


def _speech_only(audio: np.ndarray, block: int = 480) -> np.ndarray:
    """Drop silent stretches so the voiceprint describes the voice, not the room."""
    a = np.asarray(audio, dtype=np.float32).reshape(-1)
    n = a.size // block
    if n < 4:
        return a
    frames = a[: n * block].reshape(n, block)
    level = np.sqrt((frames**2).mean(axis=1))
    keep = level > max(0.003, np.percentile(level, 30) * 2)
    return frames[keep].reshape(-1) if keep.sum() >= 4 else a


def _load(path: str) -> np.ndarray:
    a, sr = sf.read(path, dtype="float32", always_2d=True)
    a = a.mean(axis=1)
    if sr != SR:
        from scipy.signal import resample_poly

        a = resample_poly(a, SR, sr).astype(np.float32)
    return a


def _record(seconds: int = 30) -> np.ndarray:
    import sounddevice as sd

    print(f"Talk normally for {seconds} seconds (anything: your day, your work)...", flush=True)
    a = sd.rec(int(seconds * SR), samplerate=SR, channels=1, dtype="float32")
    sd.wait()
    path = os.path.join(HERE, "samples", f"voice_{len(glob.glob(os.path.join(HERE, 'samples', 'voice_*.wav'))) + 1:02d}.wav")
    sf.write(path, a[:, 0], SR, subtype="PCM_16")
    print(f"Saved {path}")
    return a[:, 0]


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "test"
    vp = Voiceprint()
    mine = sorted(glob.glob(os.path.join(HERE, "samples", "*.wav")))
    if cmd == "enroll":
        if "--record" in sys.argv:
            _record()
            mine = sorted(glob.glob(os.path.join(HERE, "samples", "*.wav")))
        vp.enroll([_load(p) for p in mine])
        print(f"Voiceprint saved from {len(mine)} recordings: {PRINT_PATH}")
        return
    # test: leave-one-out scores for you, scores for other voices
    clips = [_load(p) for p in mine]
    embs = [vp.embed(c) for c in clips]
    you = []
    for i in range(len(embs)):
        p = np.mean([e for j, e in enumerate(embs) if j != i], axis=0)
        you.append(float(embs[i] @ (p / np.linalg.norm(p))))
    print(f"you (each recording vs the others): min {min(you):.2f}  median {np.median(you):.2f}")
    if vp.print is not None:
        others = sorted(glob.glob(os.path.join(HERE, "voices", "*.wav")))
        for p in others:
            print(f"  {os.path.basename(p):24s} {vp.score(_load(p)):.2f}")


if __name__ == "__main__":
    main()
