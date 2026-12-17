"""Measure how much of Lyra's own voice reaches the mic, with and without echo cancellation.

    python bench_echo.py     # stay quiet while it runs; it plays two short sentences out loud

Reports, for each mode, the mic level while Lyra talks and how many 30 ms blocks the VAD would
count as "you speaking" (those are what made Lyra stop herself before).
"""

import time

import numpy as np

from audio_engine import AudioEngine
from lyra_loop import BARGE_IN_MS, BLOCK_MS, TTS_SR, KokoroTTS

THRESHOLD = 0.012
LINE = "You didn't sound that good. What's going on? Honestly, I was thinking about music all day today."


def measure(engine: AudioEngine, clip: np.ndarray) -> dict:
    time.sleep(0.3)
    while not engine.mic_q.empty():
        engine.mic_q.get_nowait()
    engine.play(clip, TTS_SR)
    blocks, buf = [], np.zeros(0, np.float32)
    end = time.perf_counter() + clip.size / TTS_SR + 0.3
    while time.perf_counter() < end:
        buf = np.concatenate([buf, engine.mic_q.get()])
        while buf.size >= 480:
            blocks.append(float(np.sqrt(np.mean(buf[:480] ** 2))))
            buf = buf[480:]
    blocks = np.array(blocks)
    late = blocks[len(blocks) // 3:]  # after the canceller has had ~1 s to adapt
    loud = blocks > THRESHOLD
    run, longest = 0, 0
    for v in loud:
        run = run + 1 if v else 0
        longest = max(longest, run)
    return {
        "level": float(np.sqrt(np.mean(blocks**2))),
        "level_late": float(np.sqrt(np.mean(late**2))),
        "loud_blocks": int(loud.sum()),
        "blocks": len(blocks),
        "longest_ms": longest * BLOCK_MS,
    }


def main() -> None:
    clip = KokoroTTS()(LINE)
    print(f"Playing {clip.size / TTS_SR:.1f} s of Lyra twice. Please stay quiet.\n")
    rows = {}
    for name, aec in (("echo cancellation OFF", False), ("echo cancellation ON", True)):
        eng = AudioEngine(echo_cancellation=aec)
        rows[name] = measure(eng, clip)
        eng.close()
    for name, r in rows.items():
        stops = "YES, Lyra would stop herself" if r["longest_ms"] >= BARGE_IN_MS else "no"
        print(
            f"{name:22s} mic level {r['level']:.4f} (after 1 s: {r['level_late']:.4f}) | "
            f"blocks heard as 'you': {r['loud_blocks']}/{r['blocks']} | longest {r['longest_ms']} ms | false barge-in: {stops}"
        )
    off, on = rows["echo cancellation OFF"]["level_late"], rows["echo cancellation ON"]["level_late"]
    print(f"\nEcho reduced by {20 * np.log10(off / max(on, 1e-6)):.1f} dB")


if __name__ == "__main__":
    main()
