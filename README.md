# Lyra

**A voice companion that feels like talking to a person, built only from free, open-source tools.
It runs on a MacBook.**

You talk; Lyra listens, thinks and answers out loud, usually starting within a second. She can be
interrupted mid-sentence like a person. She remembers you between conversations and learns what you
teach her. She answers only your voice, and she speaks English and Urdu.

```
you speak ─► echo cancelling ─► speech-to-text ─► is it you? ─► brain (streamed) ─► voice, clause by clause ─► speaker
              (WebRTC AEC)       (Whisper, MLX)    (voiceprint)   (Groq / Ollama)     (Chatterbox / Kokoro, MLX)
```

## Features

- **Fast replies.** About 0.9 s from the end of your sentence to her voice, on an M1 Pro.
  - She starts thinking while you pause.
  - She speaks each clause as soon as it is written.
  - Openers like "Oh wow," are pre-recorded, so they play instantly.
- **Natural turn-taking.**
  - Talk over her and she stops.
  - Pause mid-sentence ("my sister said...") and she waits.
  - Trail off and she says "Mm-hm?".
  - Speakers are fine: echo cancelling removes her own voice from the mic.
- **Human voice.** Chatterbox Turbo, the most natural free voice that still runs faster than real
  time on a Mac. She can also speak in any voice you provide a sample of, with that person's consent.
- **Only your voice.** A voiceprint built from your recordings means she ignores the TV and other
  people in the room. Only you can interrupt her.
- **English and Urdu.**
  - Speak Urdu and she replies in Urdu script, in a casual Pakistani style.
  - Speak English and she switches back.
  - Mixing English words into Urdu is fine.
- **Memory.**
  - She learns about you from your conversations: facts, dates and a recap.
  - Say "Remember that..." to teach her something, and she uses it later.
  - Everything stays on your Mac.
- **Smart brain, free.**
  - Uses Groq's free API (Qwen 3.8 27B), with a second Groq model and a local Ollama model as
    instant backups when the free rate limit is hit.
  - Runs fully offline with `--llm ollama`.
- **Warm personality.** She has moods and opinions, doesn't invent shared memories, keeps talk
  clean, and says honestly that she's an AI if sincerely asked.

## Requirements

- A Mac with Apple Silicon (M1 or later). 16 GB RAM is enough. Everything local runs on MLX / Metal.
- Python 3.12 and [uv](https://docs.astral.sh/uv/) (or pip).
- [Ollama](https://ollama.com) for the local backup brain.
- Optional: a free [Groq](https://console.groq.com) API key, for a smarter brain.
- About 3 GB of disk for the models, downloaded on first run.

## Install

```bash
git clone https://github.com/Rauffranky/lyra.git
cd lyra
uv venv -p 3.12 .venv
uv pip install -p .venv/bin/python -r requirements.txt
ollama pull llama3.2:3b
```

Optional, for the smarter brain: create a key at console.groq.com (API Keys, Create API Key), then
make a file named `.env` in the project folder containing:

```
GROQ_API_KEY=your_key_here
```

`.env` is in `.gitignore`, so it is never committed. Without a key Lyra runs fully locally.

## Quick start

```bash
.venv/bin/python lyra_loop.py
```

Stay quiet for the first second: Lyra measures your room's noise to set the mic level. Then talk.
Press Ctrl+C to quit; she then saves what she learned (about 3 s).

### Make her answer only you (recommended)

```bash
.venv/bin/python voiceprint.py enroll --live   # talk for 45 s, in every language you'll use with her
.venv/bin/python voiceprint.py test            # optional: see how well it tells you apart
```

`--live` records through Lyra's own audio path (echo cancelling and noise suppression), which
changes how a voice looks to the model. Do it from where you usually sit. Clean recordings from
`record_samples.py` are used too, but live ones count for 70% of the voiceprint.

Without a voiceprint, Lyra answers anyone. If she ignores you, the terminal says so; after the chat
run `voiceprint.py add-ignored`. It shows each ignored line: answer `y` for the ones that were you,
and they are added to your voiceprint. The last 30 ignored clips are kept in `memory/ignored/`,
on your Mac only.

## Options

| Option | What it does |
| --- | --- |
| `--llm ollama` | Fully local brain (nothing leaves your Mac) |
| `--llm groq` / `--llm smart` | Groq only / Groq with local backup (`auto`, the default, picks `smart` when a key is set) |
| `--tts kokoro` | Kokoro voice: faster (about 0.13 s to start) but less human |
| `--tts say` | macOS built-in voice (English only), as a baseline |
| `--voice-ref voice.wav` | Speak in the voice from a 10-30 s recording (only with that person's consent) |
| `--urdu-voice hm_omega` | Urdu voice: `hf_alpha` (default), `hf_beta` (women); `hm_omega`, `hm_psi` (men) |
| `--anyone` | Answer any voice, not only yours |
| `--no-memory` | A fresh Lyra that doesn't remember or learn |
| `--no-barge-in` | Don't stop when you talk over her |
| `--mic-threshold 0.02` | Fixed speech level instead of measuring the room |
| `--bench` | Timed runs on built-in test sentences, no mic |
| `LYRA_DEBUG=1` | Print what the turn detector and voice check see |

## How it works

### Speed

| Trick | Saves |
| --- | --- |
| Whisper small with greedy decoding (MLX) | about 0.3 s per turn instead of 1.3 s with large-v3-turbo |
| Speculative start: reply drafted 0.2 s into your pause, thrown away if you keep talking | about 0.3 s |
| LLM streamed; each clause spoken as soon as it's complete | most of the LLM time |
| Pre-recorded openers ("Oh!", "Hmm,", "اچھا،") play instantly while the voice model renders the rest | about 0.7 s of voice start-up |
| Warm-up with the real prompt at start | the cold first turn |

### Hearing right

- The mic threshold comes from your room at start-up. A fixed one missed 44% of quiet speech.
- Whisper is told the name "Lyra", a few Pakistani words (mehndi, shaadi, dholki), and what she just
  said, so short answers are heard in context.
- Clips Whisper rates as probably not speech (typing, coughs) are dropped.
- If she can't make sense of something, she asks "Sorry, what was that?" instead of guessing.

### Only your voice

`voiceprint.py` uses a SpeechBrain ECAPA-TDNN speaker model, run with MLX in about 15 ms per turn.
It turns speech into a 192-number voice signature, and your voiceprint is the average over your
recordings. Each turn is compared with it, and other voices are ignored:
`(ignored "...": not your voice, match 0.12)`.

In tests:

| | Score (1.0 = same voice) |
| --- | --- |
| The enrolled user's sentences, clean | 0.63 to 0.91 |
| The same, through echo cancelling with fan noise added | 0.43 and up |
| 7 macOS voices, 7 AI voices, a LibriSpeech reader | 0.26 or less (1-second clips: 0.30 or less) |

| Check | Threshold |
| --- | --- |
| Full sentences (1.5 s of speech or more) | 0.35 |
| Short replies | 0.28 |
| Interrupting, judged on the first 0.3 s | 0.20 (95% of the user's clips passed, 1% of other voices) |

The whole clip is compared, silences included: trimming quiet parts first cost up to 0.2 of the
user's score.

### Urdu

- **Hearing.** Multilingual Whisper first decides between English and Urdu. Whisper often labels
  Urdu as Hindi, so that is counted as Urdu, and the text always comes out in Urdu script. When a
  sentence is too close to call, she stays in the language you were already using.
- **Replying.** The brain gets Urdu-specific style rules:
  - talk like a friend on a phone call, not like a book: react with feeling first, under 20 words,
    openers that change every time ("ارے واہ!", "ہائے، سچ میں؟", "اوہو،"), spoken words
    ("بڑا مزہ آیا", "بتائیں نا") instead of written ones, and Pakistani life (mehndi, chai, cricket)
  - always Urdu script, never Roman Urdu (the English voice can't say it)
  - feminine forms for herself ("میں سن رہی ہوں")
  - "aap", everyday words, no Hindi-only words, and English loanwords kept as Pakistanis use them
  - after English, a note tells her to answer in English, even if your memory says you like Urdu
- **Speaking.** Kokoro's Hindi voices read the Urdu script directly through espeak-ng's Urdu
  pronunciation, since spoken Urdu and Hindi sound the same. espeak says some everyday words wrongly
  ("نہیں" as "na-heen", "ہوں" with a hard n), so 38 of the most common ones use the Hindi
  pronunciation the voices were trained on (`URDU_SAYS`). Whisper heard "نہین میں ٹیک ہون" before
  that fix and "نہیں میں ٹھیک ہوں" after. It takes about 0.2 s a sentence. When
  its speech was transcribed back by Whisper, 25 of 26 words were correct. Each clause is routed by
  its script: Urdu to the Urdu voice, everything else to the main voice.
- **Limits.** The Urdu voice is a different voice from the English one, because Chatterbox has no
  Urdu.

### Memory and teaching

Each conversation is logged in `memory/` as you talk. When you quit, the brain reads it and proposes
new or outdated facts about you plus a one-line recap; the merge is done in code, so a bad answer
can't wipe her memory. Safeguards:

- Facts must use your own words, or they are dropped.
- Mishearings ("Sorry, what was that?") are skipped.
- Relative dates become real dates.
- If she crashes before learning, she learns from that conversation at the next start.

Taught knowledge works like this:

- "Remember that our office opens at 10" is saved at once.
- "Forget that..." removes it.
- Each turn, only the items that share words with what you just said are added to her prompt.

```bash
.venv/bin/python memory.py            # see what she remembers
.venv/bin/python memory.py --forget   # erase it all (asks first)
```

### Brain

Groq's free plan allows 8,000 tokens a minute per model, and Qwen only 100 replies a day. When
Groq says to wait, that model is skipped until the wait is over (no wasted round trip each turn). When a fast chat uses that up, Lyra
switches to Groq's GPT-OSS 20B, and then to the local llama3.2:3b. In an 18-reply burst: 8 Qwen,
7 GPT-OSS, 3 local, with the worst first word at 1.4 s. Each turn prints which brain answered.
Only the last 10 lines of the chat are sent; older context comes from her memory recap.

## Benchmarks (MacBook Pro M1 Pro, 16 GB)

```bash
.venv/bin/python lyra_loop.py --bench         # end-to-end timings
.venv/bin/python bench_stages.py stt          # speech-to-text alone (also: tts, samples)
.venv/bin/python bench_voices.py              # compare free English voices
.venv/bin/python bench_urdu.py                # compare free Urdu voices
.venv/bin/python bench_echo.py                # echo cancelling (stay quiet while it plays)
.venv/bin/python bench_brain.py ollama:llama3.2:3b
```

End to end (Chatterbox voice, Groq brain, Dec 2026):

| Measure | Median | Best | Worst |
| --- | --- | --- | --- |
| Voice ready after you stop talking | 0.73 s | 0.50 s | 0.83 s |
| Heard by you, including the pause that confirms you finished | 0.93 s | 0.70 s | 1.03 s |

Every reply opened with an instant pre-recorded reaction.

English voices compared (`voices/results.json`):

| Voice | First word | Speed vs real time |
| --- | --- | --- |
| Kokoro | 120-135 ms | 13-15x |
| Pocket TTS | 166-275 ms | 7-8x |
| **Chatterbox Turbo (default)** | 687 ms (hidden by instant openers) | 2.7x |
| Qwen3-TTS 0.6B | 860 ms | 2.2x |

Echo cancelling on MacBook Pro speakers: echo reduced by 25 dB, with no false interruptions.

## Privacy

| Stays on your Mac | Sent out |
| --- | --- |
| Speech-to-text, the voiceprint, the voice, memory, conversation logs | The text of what you say, to Groq for replies (only when a key is set) |

- `--llm ollama` keeps everything local.
- `.env`, `memory/`, your recordings in `samples/` and benchmark results are all in `.gitignore`.

## Project layout

| File | What it is |
| --- | --- |
| `lyra_loop.py` | The app: listening, turn-taking, brain, voices, persona |
| `audio_engine.py` | Full-duplex audio with WebRTC echo cancelling (LiveKit) |
| `memory.py` | Learning from conversations and taught knowledge |
| `voiceprint.py` | Speaker recognition: only answer your voice |
| `record_samples.py` | Record your voice for the voiceprint and accuracy tests |
| `bench_*.py` | Benchmarks for stages, voices, Urdu, echo and brains |

## Built with

All free and open:

| Part | Project | License |
| --- | --- | --- |
| Speech-to-text | [Whisper](https://github.com/openai/whisper) | MIT |
| Running Whisper | [mlx-whisper](https://github.com/ml-explore/mlx-examples) | MIT |
| Voices | [Chatterbox Turbo](https://github.com/resemble-ai/chatterbox) | MIT |
| Voices, Urdu | [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | Apache-2.0 |
| Running the voices | [mlx-audio](https://github.com/Blaizzy/mlx-audio) | MIT |
| Speaker recognition | [SpeechBrain ECAPA-TDNN](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) | Apache-2.0 |
| Pronunciation | [misaki](https://github.com/hexgrad/misaki) | Apache-2.0 |
| Pronunciation | [espeak-ng](https://github.com/espeak-ng/espeak-ng) | GPL-3.0 |
| Echo cancelling | [LiveKit](https://github.com/livekit/python-sdks) (WebRTC audio processing) | Apache-2.0 |
| Local brain | [Ollama](https://ollama.com) running Llama 3.2 3B | Llama 3.2 Community License |
| Cloud brain | [Groq](https://groq.com) free API running Qwen and GPT-OSS | Apache-2.0 models |

## License

[MIT](LICENSE). The models and libraries above keep their own licenses.
