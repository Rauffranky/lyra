"""Record your own voice reading test sentences, to measure speech-to-text accuracy on YOUR voice.

    python record_samples.py

For each sentence: press Enter, read it out loud in your normal voice, press Enter again.
Saves samples/NN.wav (16 kHz mono) and samples/refs.json (the text you read).
"""

import json
import os
import queue

import numpy as np
import sounddevice as sd
import soundfile as sf

SR = 16_000
OUT = "samples"
SENTENCES = [
    "Hey Lyra, how are you doing today?",
    "My wife said I work too hard these days.",
    "I don't drink coffee, I prefer tea.",
    "The latency is about one point two seconds right now.",
    "We support multiple languages, like English, Urdu and Arabic.",
    "I'm just testing you to see how fast you answer.",
    "Can you remind me to call my brother on Friday evening?",
    "Honestly, the voice sounds a bit robotic when you talk quickly.",
    "I'm building a business in the United Arab Emirates.",
    "What do you think about learning to play the guitar?",
    "Nothing much, I'm just sitting at my desk with my laptop.",
    "Wait, just listen to me for a second.",
]


def record_one() -> np.ndarray:
    q: queue.Queue = queue.Queue()
    with sd.InputStream(samplerate=SR, channels=1, dtype="float32", callback=lambda d, *_: q.put(d[:, 0].copy())):
        input("    recording... press Enter when done ")
    chunks = []
    while not q.empty():
        chunks.append(q.get())
    return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    refs = {}
    print(f"{len(SENTENCES)} sentences. Speak the way you normally talk to Lyra.\n")
    for i, text in enumerate(SENTENCES, 1):
        print(f'[{i}/{len(SENTENCES)}] "{text}"')
        input("    press Enter, then read it ")
        audio = record_one()
        level = float(np.sqrt(np.mean(audio**2))) if audio.size else 0.0
        name = f"{i:02d}.wav"
        sf.write(os.path.join(OUT, name), audio, SR, subtype="PCM_16")
        refs[name] = text
        print(f"    saved {name} ({audio.size / SR:.1f} s, level {level:.3f})\n")
    with open(os.path.join(OUT, "refs.json"), "w") as f:
        json.dump(refs, f, indent=2)
    print(f"Done. {len(refs)} recordings in ./{OUT}/")


if __name__ == "__main__":
    main()
