"""Full-duplex audio with echo cancellation.

Speaker and microphone run in ONE CoreAudio stream (48 kHz). Each block, the exact audio being
played and the mic audio captured at the same moment are passed, as a pair, to a worker thread
that runs WebRTC's echo canceller (via LiveKit's AudioProcessingModule): the played audio is the
"reverse" signal and the mic audio is cleaned against it. That is what lets Lyra hear you while
she talks, without hearing herself.

The audio callback itself only copies buffers, so a busy GPU or a slow model can't make it miss
its deadline (which is what causes clicks and dropouts).
"""

from __future__ import annotations

import queue
import threading

import numpy as np
import sounddevice as sd
from livekit import rtc

SR = 48_000
FRAME = 480  # 10 ms: the frame size WebRTC's audio processing works in
BLOCK = FRAME  # 10 ms per callback; the callback only copies, so it keeps up
MIC_SR = 16_000  # what Whisper and the VAD want


def _to_i16(x: np.ndarray) -> bytes:
    return (np.clip(x, -1.0, 1.0) * 32767).astype(np.int16).tobytes()


def resample(x: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to or x.size == 0:
        return x.astype(np.float32)
    n = int(round(x.size * sr_to / sr_from))
    return np.interp(np.linspace(0, x.size - 1, n), np.arange(x.size), x).astype(np.float32)


class AudioEngine:
    def __init__(self, echo_cancellation: bool = True) -> None:
        self.aec = echo_cancellation
        self.apm = rtc.AudioProcessingModule(
            echo_cancellation=echo_cancellation,
            noise_suppression=echo_cancellation,
            high_pass_filter=True,
            auto_gain_control=False,  # keep loudness steady for the energy VAD
        )
        self._play = np.zeros(0, np.float32)
        self._lock = threading.Lock()
        self._pairs: queue.Queue = queue.Queue()
        self.mic_q: queue.Queue[np.ndarray] = queue.Queue()
        self.underflows = 0  # speaker ran dry mid-block (audible click)
        self.overflows = 0  # mic data was lost
        threading.Thread(target=self._process, daemon=True).start()
        self.stream = sd.Stream(
            samplerate=SR, blocksize=BLOCK, channels=1, dtype="float32", latency="low", callback=self._callback
        )
        self.stream.start()
        lat_in, lat_out = self.stream.latency
        self.delay_ms = int((lat_in + lat_out) * 1000)
        self.apm.set_stream_delay_ms(self.delay_ms)

    @property
    def glitches(self) -> int:
        return self.underflows + self.overflows

    # ---- playback side
    def play(self, clip: np.ndarray, sr: int) -> None:
        """Queue audio to play right after whatever is already playing."""
        x = resample(clip, sr, SR)
        with self._lock:
            self._play = np.concatenate([self._play, x])

    def remaining(self) -> int:
        """Samples still waiting to be played."""
        return self._play.size

    def stop(self) -> None:
        with self._lock:
            self._play = np.zeros(0, np.float32)

    # ---- the audio thread: copy only
    def _callback(self, indata, outdata, frames, time_info, status) -> None:
        if status.output_underflow:
            self.underflows += 1
        if status.input_overflow:
            self.overflows += 1
        with self._lock:
            out = self._play[:frames]
            self._play = self._play[frames:]
        if out.size < frames:
            out = np.pad(out, (0, frames - out.size))
        outdata[:, 0] = out
        self._pairs.put((out, indata[:, 0].copy()))

    # ---- worker: echo cancelling, then 48 kHz -> 16 kHz
    def _process(self) -> None:
        while True:
            out, mic = self._pairs.get()
            n = min(out.size, mic.size) // FRAME * FRAME
            cleaned = []
            for i in range(0, n, FRAME):
                self.apm.process_reverse_stream(rtc.AudioFrame(_to_i16(out[i:i + FRAME]), SR, 1, FRAME))
                fwd = rtc.AudioFrame(_to_i16(mic[i:i + FRAME]), SR, 1, FRAME)
                self.apm.process_stream(fwd)
                cleaned.append(np.frombuffer(fwd.data, dtype=np.int16).astype(np.float32) / 32768)
            if not cleaned:
                continue
            x = np.concatenate(cleaned)
            # Average each 3 samples (a gentle low-pass), then keep one: 48 kHz -> 16 kHz.
            m = x.size // 3 * 3
            self.mic_q.put(x[:m].reshape(-1, 3).mean(axis=1).astype(np.float32))

    def close(self, timeout: float = 2.0) -> None:
        """Stop the audio. CoreAudio's stop() can hang forever after Ctrl+C, so abort it (drops
        whatever is still queued, which is fine on exit) and never wait more than `timeout`."""

        def _close():
            try:
                self.stream.abort()
                self.stream.close()
            except Exception:
                pass

        t = threading.Thread(target=_close, daemon=True)
        t.start()
        t.join(timeout)
