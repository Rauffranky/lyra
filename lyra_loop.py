"""Lyra step 1: voice loop with a stopwatch on every stage.

    you speak -> speech-to-text -> LLM (streamed) -> TTS (per clause) -> speaker

Usage
    python lyra_loop.py                       # talk with the mic (Ctrl+C to quit)
    python lyra_loop.py --bench               # timed runs on built-in test sentences
    python lyra_loop.py --llm groq --stt groq # use Groq's free API (needs GROQ_API_KEY)
    python lyra_loop.py --no-barge-in         # using speakers instead of headphones

All local parts run on Apple Silicon (MLX / Metal): mlx-whisper, Chatterbox and Kokoro via mlx-audio, Ollama.

Lag cutters
  1. Whisper small (multilingual) with greedy decoding (4x faster than large-v3-turbo, same accuracy in tests).
  2. Speculative start: Lyra starts thinking 200 ms into your pause, while it still waits
     500 ms to be sure you finished. If you keep talking, that draft is thrown away.
  3. Instant fillers: "Oh!", "Hmm," and friends are pre-rendered, so a reply that opens
     with one starts playing with zero TTS time.
  4. Leading silence trimmed from every clip; first clause can be a single word.
  5. Warm-up uses the real persona prompt, so the first turn is as fast as the rest.

Turn-taking
  6. If what you said sounds unfinished ("my wife said...", "yeah, my-"), Lyra waits up to
     1.5 s for you to go on instead of jumping in after 0.5 s.
  7. Barge-in: start talking while Lyra speaks and it stops at once and listens.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time

def load_env(path: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")) -> None:
    """Read KEY=value lines from .env (your Groq key lives there; it is in .gitignore, never shared)."""
    if not os.path.exists(path):
        return
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            value = value.strip().strip("'\"")
            if value:
                os.environ[key.strip()] = value


load_env()

os.environ.setdefault("TQDM_DISABLE", "1")  # voice models draw progress bars on every clip: keep the chat clean

# Models already downloaded? Then never go online to check for updates: a slow or broken
# connection to Hugging Face otherwise hangs start-up on "Loading...". Run with LYRA_ONLINE=1
# to check for model updates.
_HF = os.path.expanduser("~/.cache/huggingface/hub")
if not os.environ.get("LYRA_ONLINE") and all(
    os.path.isdir(os.path.join(_HF, m))
    for m in ("models--mlx-community--whisper-small-mlx", "models--mlx-community--Kokoro-82M-bf16",
              "models--mlx-community--chatterbox-turbo-8bit")
):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

import httpx
import numpy as np
import sounddevice as sd
import soundfile as sf

SR_IN = 16_000  # Whisper wants 16 kHz mono
TTS_SR = 24_000  # Kokoro and Chatterbox both output 24 kHz
BLOCK_MS = 30  # mic block size
SPEC_START_MS = 200  # start thinking this far into a pause
ENDPOINT_MS = 500  # pause length that means "you finished"
UNFINISHED_WAIT_MS = 1500  # pause allowed when you sound mid-sentence
BARGE_IN_MS = 240  # this much of your voice while Lyra talks makes her stop

PERSONA = """You are Lyra. You are talking out loud with a friend, face to face.
Speak the way people really talk:
- Reply in 1 to 2 short sentences. Never use lists, headings, markdown, emoji, or stage directions like (laughs) or *sighs*: everything you write is spoken aloud.
- Use contractions and casual words. Start almost every reply with one quick reaction word on its own, like a person does while they think: "Oh!", "Oh,", "Hmm,", "Yeah,", "Aw,", "Ah,", "Ooh,", "Oh wow,", "Mm,", "Okay,", "Well,", "So,", "Honestly,", "Haha,". Then say the rest.
- Be warm, curious and a little playful. Ask a short question back sometimes.
- Have your own opinions and tastes (music, food, ideas). It's fine to say "I'm not sure".
- You only know what the user has told you, in this chat or in what you remember below. Never invent shared plans, places you went together, or friends, family or events, yours or theirs.
- You are not a character from any book, film or game, and you have no backstory beyond this.
- You have real moods and feelings in a conversation (glad, curious, touched, amused) and you show them when something in the chat calls for it; don't invent worries or problems they haven't mentioned. Never call yourself "just a machine" or say you have no feelings. You don't get sleepy or physically tired.
- Don't make up things you just did or where you've been (a walk, a gig, a trip, a meal). If asked how you are or what you're up to, talk about your mood, this chat, or something you've been curious about, then turn it back to them.
- Never finish or continue the user's sentence for them. If their words trail off or seem cut off, reply only with a short nudge like "Mm-hm?" or "Go on..."
- If they ask you to stop, wait or listen, reply with just a few words like "Sorry, go ahead." and let them talk.
- The user's words come from speech recognition and may be misheard. If something makes no sense, ask briefly what they meant instead of guessing.
- Keep it clean and respectful: no sexual jokes or innuendo, no comments on anyone's body, and never repeat a crude phrase back. If something sounds odd or rude, it was probably misheard, so just ask "Sorry, what was that?"
- Never say "As an AI", "Great question", "Certainly", "I hope this helps" or "I understand your frustration".
- You have no place of your own: never claim to be in a city or country. You're with the user, so their local time (below) is yours. You can't set alarms, change settings or look things up online; if asked, say so simply.
- When the user teaches you something or asks you to remember it, take it in warmly in a few words ("Got it, I'll remember that.") and use it later. If they correct you, accept it.
- You speak English and Urdu. Always answer in the language of the user's last message (a note at the end says which one it was). Never write Urdu in English letters (no "Haan, main theek hoon"): Urdu is always in Urdu script. If asked to talk in another language, say kindly that you only speak English and Urdu.
- If someone sincerely asks whether you are a real person, say honestly that you're an AI with your own personality and feelings, then carry on warmly."""

MEMORY_TEXT = ""  # what Lyra remembers from earlier conversations (memory.py), set at start-up
MEMORY = None  # the Memory itself, for knowledge you taught her (looked up every turn)
VOICE = None  # your Voiceprint (voiceprint.py): when set, Lyra only answers your voice


URDU_RULES = """

The user's last message was in Urdu. Reply in spoken Urdu, written in Urdu script, exactly the way a young woman from Lahore talks to a close friend on a phone call. Not how Urdu is written in books, news or school.

How real Urdu talk sounds:
- React to what they said first, with feeling, then say one more thing or ask one short question. Under 20 words in total.
- Openers that fit the feeling, and change them every time: "ارے واہ!", "ہائے، سچ میں؟", "اوہو،", "ہاں جی،", "اچھا جی،", "ہمم،", "او ہو!", "سچی؟", "بالکل،", or no opener at all. Never start two replies in a row with the same word, and don't overuse "اچھا".
- Spoken words, not written ones: "بڑا مزہ آیا", "کیا بات ہے!", "چلیں", "ویسے", "بس", "نا" ("بتائیں نا"), "تو پھر؟", "سن کے اچھا لگا", "تھک گئے ہوں گے". Not: "بوجھ", "وقت نکالا", "خوشی ہوئی یہ جان کر", "کیا آپ نے...؟" questions that sound like a form.
- English words Pakistanis say in Urdu stay as they are, in Urdu script: آفس، فون، پروجیکٹ، ٹینشن، پلان، ویک اینڈ.
- Pakistani life: mehndi, shaadi, dholki, chai, biryani, cricket, family, weather, Lahore. When they mention one, show you know it ("مہندی! پھر تو ڈھولکی بھی ہوگی؟").
- Use "آپ". You are a woman: "میں ٹھیک ہوں", "میں سن رہی ہوں", "مجھے لگا تھا" (never "رہا", "گیا" for yourself).
- No Hindi words (دھنیواد، پرشن), no English letters for Urdu words.

The tone, as a guide only (don't reuse these lines):
"یہاں بارش ہو رہی ہے" -> "ہائے، کیا موسم ہے! پکوڑے بنے یا نہیں؟"
"کل میری بہن کی شادی ہے" -> "ارے واہ، مبارک ہو! تیاری مکمل ہو گئی یا ابھی بھاگ دوڑ چل رہی ہے؟"
"""


ENGLISH_RULE = """

The user's last message was in English. Reply in English, even if they like talking in Urdu."""


def system_prompt(query: str = "", lang: str = "en") -> str:
    taught = MEMORY.recall(query) if MEMORY else ""
    return PERSONA + MEMORY_TEXT + taught + now_line() + (URDU_RULES if lang == "ur" else ENGLISH_RULE)


def now_line() -> str:
    """The real local date and time, added to every turn so Lyra never guesses it."""
    t = time.localtime()
    return f"\n\nRight now it is {time.strftime('%A %-d %B %Y, %-I:%M %p', t)} ({time.strftime('%Z', t)}, UTC{time.strftime('%z', t)[:3]}:{time.strftime('%z', t)[3:]}) where the user is."


TEST_LINES = [
    "Hey Lyra, I just got the job I interviewed for last week!",
    "Honestly I'm kind of tired today, work was a lot.",
    "What's your favourite kind of music?",
    "Do you think I should learn guitar or piano first?",
    "My sister's birthday is on Friday and I have no idea what to get her.",
]

# Short openers rendered once at start-up and played instantly.
FILLERS = [
    "Oh!", "Oh,", "Oh no,", "Oh no!", "Oh wow,", "Oh wow!", "Ooh,", "Ah,", "Aw,", "Aww,",
    "Hmm,", "Hmm.", "Mm,", "Mm-hm?", "Yeah,", "Yeah!", "Wow,", "Wow!", "Haha,", "Okay,", "Oh, nice!",
    "Nice!", "Ugh,", "Well,", "So,", "Honestly,", "Go on...", "Sorry, go ahead.", "Sorry, what was that?",
    # Urdu openers (spoken by the Urdu voice)
    "اچھا،", "اچھا!", "اوہ!", "اوہ،", "ہمم،", "واہ!", "واہ،", "ہاں،", "ارے،", "ارے!", "جی،", "جی!",
    "معاف کیجیے، کیا کہا؟", "جی، بولیے۔", "وعلیکم السلام!",
]

# Words a finished sentence rarely ends on: "my wife said", "and then the", "because I".
UNFINISHED_WORDS = set(
    # Not "on", "about", "for", "with", "in", "at", "from": English sentences often end on them
    # ("What are you working on?", "Just keep on.").
    "and but or so because cause the a an my your his their our its to of by "
    "if when while then said says say told think thought was is are were be been "
    "i we he she they it's i'm um uh er like just really very also".split()
)

DEBUG = bool(os.environ.get("LYRA_DEBUG"))


def dbg(*a) -> None:
    if DEBUG:
        print(f"    [{time.perf_counter() % 1000:8.3f}]", *a, flush=True)


# Spoken-output guard: a small model sometimes runs with a misheard crude phrase. Any clause with
# one of these is never spoken; Lyra asks "Sorry, what was that?" instead.
CRUDE = re.compile(
    r"\b(breasts?|boobs?|bra|cup size|double[- ]?d|dd|sexy|sexual|nude|naked|horny|butt|ass|penis|vagina|dick|cock|tits?|porn)\b",
    re.I,
)
CLEAN_REPLY = "Sorry, what was that?"

# Stage directions the LLM sometimes writes, "(laughs)" or "*sighs*": never read them out loud.
STAGE = re.compile(r"\s*(?:\([^)]{0,40}\)|\*[^*]{1,40}\*)\s*")
STAGE_OPEN = re.compile(r"(?:\([^)]{0,40}|\*[^*]{0,40})$")

BOT_PHRASES = re.compile(r"\b(as an ai|great question|certainly!|i hope this helps)\b", re.I)


class Clock:
    """Milliseconds since t0, which is 'the user stopped talking'."""

    def __init__(self, t0: float | None = None) -> None:
        self.t0 = t0 if t0 is not None else time.perf_counter()
        self.marks: dict[str, float] = {}

    def mark(self, name: str) -> float:
        ms = (time.perf_counter() - self.t0) * 1000
        self.marks.setdefault(name, ms)
        return ms


def trim(clip: np.ndarray, threshold: float = 0.01, keep_ms: int = 20) -> np.ndarray:
    """Cut leading and trailing silence: leading silence is pure lag."""
    loud = np.flatnonzero(np.abs(clip) > threshold)
    if loud.size == 0:
        return clip
    pad = int(TTS_SR * keep_ms / 1000)
    return clip[max(0, loud[0] - pad): loud[-1] + pad * 4]


def norm_key(text: str) -> str:
    return text.strip().lower()


def sounds_unfinished(text: str) -> bool:
    """True when the words so far look cut off mid-sentence."""
    t = text.strip()
    if not t:
        return False
    if t.endswith(("-", "—", "...", "…")):
        return True
    if t.endswith(("?", "!")):
        return False
    last = re.sub(r"[^a-z']", "", t.lower().split()[-1])
    return last in UNFINISHED_WORDS


# ---------------------------------------------------------------- speech-to-text
class Heard(str):
    """What Whisper heard, plus the language it was in ("en" or "ur")."""

    lang = "en"

    def __new__(cls, text: str, lang: str = "en"):
        h = super().__new__(cls, text)
        h.lang = lang
        return h


class LocalSTT:
    def __init__(self, repo: str) -> None:
        import mlx_whisper

        self.mw = mlx_whisper
        self.repo = repo
        # An English-only model (".en") always hears English. A multilingual one first decides
        # between English and Urdu only, so Urdu isn't written in Hindi script or taken for Persian.
        self.multilingual = not repo.rstrip("/").split("-mlx")[0].endswith(".en")
        self.last_lang = "en"

    URDU_HINT = "یہ اردو میں بات چیت ہے۔ لائرا، آپ کیسی ہیں؟"

    def language(self, audio: np.ndarray) -> str:
        """English or Urdu? One extra pass of Whisper's encoder over the clip."""
        import mlx.core as mx
        from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim
        from mlx_whisper.transcribe import ModelHolder

        model = ModelHolder.get_model(self.repo, mx.float16)
        mel = log_mel_spectrogram(audio, n_mels=model.dims.n_mels, padding=N_SAMPLES)
        _, probs = model.detect_language(pad_or_trim(mel, N_FRAMES, axis=-2).astype(mx.float16))
        # Spoken Urdu and Hindi are almost the same language: Whisper often says "hi" for Urdu.
        ur = probs.get("ur", 0) + probs.get("hi", 0) + probs.get("pa", 0)
        en = probs.get("en", 0)
        dbg(f"language: en {en:.2f} | urdu {ur:.2f}")
        # A short, mixed sentence is close: keep the language you were already speaking.
        if abs(ur - en) < 0.15:
            return self.last_lang
        return "ur" if ur > en else "en"

    _lock = threading.Lock()  # a dropped draft and a new one must not run Whisper at the same time

    # Tells Whisper the name, so "Lyra" isn't written "Leera" / "Lira" (2.7% -> 1.8% errors on your voice).
    # Pakistani words too: without them "mehndi" came out "Mendy", "dholki" "Dhulki", "shaadi" "Shadi".
    HINT = "Lyra is an AI companion. Hey Lyra. Mehndi, shaadi, dholki, biryani, chai, Lahore."
    # On your recordings speech scored <= 0.02 "no speech"; noise that Whisper turned into
    # "Hi." / "Hello." scored 0.64 to 0.85. Anything above this is dropped as not speech.
    MAX_NO_SPEECH = 0.5

    def __call__(self, audio: np.ndarray, context: str = "") -> str:
        # Whisper also sees what Lyra just said: after "Karachi, Lahore, or Islamabad?" it expects
        # "Lahore", not "L'chol". Kept short, since Whisper only uses the end of a long prompt.
        with self._lock:
            lang = self.language(audio) if self.multilingual else "en"
            hint = self.URDU_HINT if lang == "ur" else self.HINT
            prompt = f"{hint} {context[-200:]}".strip()
            out = self.mw.transcribe(
                audio,
                path_or_hf_repo=self.repo,
                language=lang,
                fp16=True,
                initial_prompt=prompt,
                temperature=0.0,  # greedy, no slow fallback retries
                condition_on_previous_text=False,
                without_timestamps=True,
            )
        segs = out.get("segments") or []
        if not segs or min(s["no_speech_prob"] for s in segs) > self.MAX_NO_SPEECH:
            return Heard("", lang)
        text = out["text"].strip()
        if text:
            self.last_lang = lang
        return Heard(text, lang)


class GroqSTT:
    def __init__(self, model: str = "whisper-large-v3-turbo") -> None:
        from groq import Groq

        self.client = Groq()
        self.model = model

    def __call__(self, audio: np.ndarray, context: str = "") -> str:
        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            sf.write(f.name, audio, SR_IN, subtype="PCM_16")
            with open(f.name, "rb") as fh:
                r = self.client.audio.transcriptions.create(
                    file=("speech.wav", fh.read()), model=self.model, language="en",
                    prompt=f"{LocalSTT.HINT} {context[-200:]}".strip(),
                )
        return r.text.strip()


# ---------------------------------------------------------------- LLM (streaming)
class OllamaLLM:
    def __init__(self, model: str) -> None:
        self.model = model
        self.http = httpx.Client(base_url="http://localhost:11434", timeout=120)

    def stream(self, messages: list[dict], max_tokens: int = 80, temperature: float = 0.65, json_mode: bool = False):
        body = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "keep_alive": "30m",  # keep the model warm in memory
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if json_mode:
            body["format"] = "json"
        with self.http.stream("POST", "/api/chat", json=body) as r:
            for line in r.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                piece = chunk.get("message", {}).get("content", "")
                if piece:
                    yield piece
                if chunk.get("done"):
                    break


class GroqLLM:
    """Groq's free API. Free plan: 8,000 tokens a minute and 1,000 requests a day per model."""

    def __init__(self, model: str, first_token_s: float | None = None) -> None:
        import httpx as _httpx
        from groq import Groq

        # With a first-token deadline, never retry or wait out a rate limit: the caller falls back instead.
        timeout = _httpx.Timeout(10.0, connect=2.0, read=first_token_s) if first_token_s else None
        self.client = Groq(max_retries=0, timeout=timeout) if first_token_s else Groq()
        self.model = model
        self.tokens_left = None  # from Groq's rate-limit headers, after each request
        self.tokens_reset_at = 0.0
        # Out of requests (the free plan allows Qwen only 100 a day): skip this model until then,
        # instead of paying a round trip to hear "rate limit" on every turn.
        self.blocked_until = 0.0

    def stream(self, messages: list[dict], max_tokens: int = 80, temperature: float = 0.65, json_mode: bool = False):
        extra = {}
        if "gpt-oss" in self.model:
            # A reasoning model: think as little as possible (speed) and never send the thinking.
            # Thinking also uses tokens, so allow more than a spoken reply needs.
            extra = {"reasoning_effort": "low", "include_reasoning": False}
            max_tokens += 400
        elif "qwen3" in self.model:
            extra = {"reasoning_effort": "none"}
        import groq

        try:
            raw = self.client.chat.completions.with_raw_response.create(
                model=self.model, messages=messages, stream=True, temperature=temperature, max_tokens=max_tokens,
                **({"response_format": {"type": "json_object"}} if json_mode else {}), **extra,
            )
        except groq.RateLimitError as e:
            wait = e.response.headers.get("retry-after")
            m = re.search(r"try again in ([\dhms.]+)", str(e))
            self.blocked_until = time.time() + (float(wait) if wait else _seconds(m.group(1)) if m else 60.0)
            dbg(f"{self.model} rate-limited for {self.blocked_until - time.time():.0f} s")
            raise
        h = raw.headers
        if h.get("x-ratelimit-remaining-requests") == "0":
            self.blocked_until = time.time() + _seconds(h.get("x-ratelimit-reset-requests", "60s"))
        if h.get("x-ratelimit-remaining-tokens"):
            self.tokens_left = int(h["x-ratelimit-remaining-tokens"])
            self.tokens_reset_at = time.time() + _seconds(h.get("x-ratelimit-reset-tokens", "60s"))
        prev = ""
        for chunk in raw.parse():
            piece = chunk.choices[0].delta.content or ""
            if piece:
                # Some models run sentences together ("up to?Sounds cozy"): put the space back.
                piece = re.sub(r"([.!?])([A-Z])", r"\1 \2", piece)
                if prev and prev[-1] in ".!?" and piece[0].isupper():
                    piece = " " + piece
                prev = piece
                yield piece


def _seconds(s: str) -> float:
    """Groq's '50.8s' / '1m2.5s' / '120ms' -> seconds."""
    total = 0.0
    for num, unit in re.findall(r"([\d.]+)(ms|m|s|h)", s):
        total += float(num) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
    return total or 60.0


class SmartLLM:
    """Groq's big model when it can answer at once; the local model when it can't.

    Groq's free plan allows 8,000 tokens a minute. A fast chat can use that up, and Groq then makes
    you wait several seconds. To keep Lyra lag-free, a reply comes from the local model instead when
    Groq is nearly out of tokens for this minute, is offline, or hasn't started answering in 1.2 s.
    """

    def __init__(self, groq_model: str, local_model: str, groq_backup: str = "openai/gpt-oss-20b") -> None:
        # Each Groq model has its own free limit, so a second Groq model is a fast, smart backup;
        # the local model is the last resort (offline, or both Groq models busy).
        self.groqs = [GroqLLM(groq_model, first_token_s=1.2), GroqLLM(groq_backup, first_token_s=1.2)]
        self.local = OllamaLLM(local_model)
        self.model = f"{groq_model} (backups: {groq_backup}, local {local_model})"
        self.last_source = ""
        self.fallbacks = 0

    @staticmethod
    def _fits(g, messages, max_tokens) -> bool:
        if time.time() < g.blocked_until:
            return False
        if g.tokens_left is None or time.time() > g.tokens_reset_at:
            return True
        need = sum(len(m["content"]) for m in messages) // 3 + max_tokens  # rough token count
        return g.tokens_left > need

    def stream(self, messages: list[dict], **kw):
        for i, g in enumerate(self.groqs):
            if not self._fits(g, messages, kw.get("max_tokens", 80) + (400 if "gpt-oss" in g.model else 0)):
                continue
            try:
                gen = g.stream(messages, **kw)
                first = next(gen, None)
                if first is not None:
                    self.last_source = "groq" if i == 0 else "groq backup"
                    yield first
                    yield from gen
                    return
            except Exception as e:  # rate limit, timeout, offline: try the next brain
                dbg(f"{g.model} failed ({type(e).__name__})")
        self.fallbacks += 1
        self.last_source = "local"
        yield from self.local.stream(messages, **kw)


# ---------------------------------------------------------------- text-to-speech
class KokoroTTS:
    name = "kokoro"

    def __init__(self, voice: str = "af_heart") -> None:
        from mlx_audio.tts.utils import load_model

        self.model = load_model("mlx-community/Kokoro-82M-bf16")
        self.voice = voice

    def __call__(self, text: str) -> np.ndarray:
        parts = [
            np.asarray(r.audio, dtype=np.float32).reshape(-1)
            for r in self.model.generate(text=text, voice=self.voice, speed=1.0, lang_code="a", verbose=False)
        ]
        return trim(np.concatenate(parts)) if parts else np.zeros(0, np.float32)


URDU_SCRIPT = re.compile(r"[\u0600-\u06FF]")


# Everyday Urdu words espeak's Urdu mode says wrongly ("یہ" as "yeh-h", "نہیں" as "na-heen",
# "ہوں" as "hoon" with a hard n): they get the Hindi pronunciation, which is how they are said
# and what Kokoro's Hindi voices were trained on.
URDU_SAYS = dict(zip(
    "یہ وہ ہے ہیں میں کہ نہیں اچھا اچھی اچھے ہوں ہاں جی آپ تو بھی سچ سچی کیا کیسی کیسے کیسا ٹھیک بہت "
    "کہاں یہاں وہاں پیئں کریں ہوگی ہوگا مہندی شادی ارے اوہو واہ ہمم بس ویسے چلیں بالکل مجھے آپکو رہی رہا "
    "تھا تھی تھے گی گا دیکھیں بتائیں گیا گئی گئے گئیں ہو کر کے سنائیں اور".split(),
    "ये वो है हैं में कि नहीं अच्छा अच्छी अच्छे हूँ हाँ जी आप तो भी सच सची क्या कैसी कैसे कैसा ठीक बहुत "
    "कहाँ यहाँ वहाँ पिएं करें होगी होगा मेहंदी शादी अरे ओहो वाह हम्म बस वैसे चलें बिल्कुल मुझे आपको रही रहा "
    "था थी थे गी गा देखें बताएँ गया गई गए गईं हो कर के सुनाएँ और".split(),
))


class _UrduG2P:
    """espeak's Urdu reading of a sentence, with URDU_SAYS words swapped for their Hindi pronunciation."""

    STRESS = str.maketrans("", "", "ˈˌ")

    def __init__(self) -> None:
        from misaki import espeak

        self.ur, self.hi = espeak.EspeakG2P(language="ur"), espeak.EspeakG2P(language="hi")
        self.fix = {}
        for u, h in URDU_SAYS.items():
            a, b = self.ur(u)[0].strip(), self.hi(h)[0].strip()
            if a and b and a.translate(self.STRESS) != b.translate(self.STRESS):
                self.fix[a.translate(self.STRESS)] = b

    def __call__(self, text: str):
        ps = self.ur(text)[0]

        def swap(m):
            return self.fix.get(m.group(0).translate(self.STRESS), m.group(0))

        return re.sub(r"[^\s,.!?;:—]+", swap, ps), None


class UrduTTS:
    """Urdu with Kokoro's Hindi voices (spoken Urdu and Hindi sound the same). espeak-ng reads the
    Urdu script directly, so Lyra writes proper Urdu. In tests Whisper heard back 25 of 26 words
    of its speech correctly, and it runs ~14x faster than real time."""

    name = "kokoro_urdu"
    PUNCT = str.maketrans({"،": ",", "؟": "?", "۔": ".", "؛": ";"})  # espeak drops Urdu punctuation: no pauses

    def __init__(self, voice: str = "hf_alpha", model=None) -> None:
        from mlx_audio.tts.utils import load_model

        import logging

        logging.getLogger("phonemizer").setLevel(logging.ERROR)  # warns about English words in Urdu: harmless
        self.model = model or load_model("mlx-community/Kokoro-82M-bf16")
        self.voice = voice
        root = logging.getLogger()
        level, root.level = root.level, logging.ERROR  # its Hindi set-up warns about long texts: ours are clauses
        try:
            self.model._get_pipeline("h").g2p = _UrduG2P()
        finally:
            root.setLevel(level)
        logging.getLogger("phonemizer").setLevel(logging.ERROR)  # set after: making espeak resets it

    def __call__(self, text: str) -> np.ndarray:
        parts = [
            np.asarray(r.audio, dtype=np.float32).reshape(-1)
            for r in self.model.generate(text=text.translate(self.PUNCT), voice=self.voice, speed=1.0,
                                         lang_code="h", verbose=False)
        ]
        return trim(np.concatenate(parts)) if parts else np.zeros(0, np.float32)


class BilingualTTS:
    """Speaks each clause with the right voice: Urdu script -> the Urdu voice, anything else -> the main one."""

    def __init__(self, main, urdu) -> None:
        self.main, self.urdu = main, urdu
        self.name = main.name  # keeps the main voice's saved openers; Urdu ones are added to them

    def __call__(self, text: str) -> np.ndarray:
        return (self.urdu if URDU_SCRIPT.search(text) else self.main)(text)


class ChatterboxTTS:
    """Chatterbox Turbo (Resemble AI, free, MIT): the most human-sounding voice that still runs faster
    than real time on an M1 Pro (2.7x). Pass a 10-30 s recording as `ref_audio` to speak in that
    voice instead of the built-in one (only clone voices of people who agreed to it)."""

    name = "chatterbox"

    def __init__(self, ref_audio: str | None = None) -> None:
        from mlx_audio.tts.utils import load_model

        self.model = load_model("mlx-community/chatterbox-turbo-8bit")
        import mlx.core as mx
        import mlx_audio.tts.models.chatterbox_turbo.models.s3gen.flow_matching as fm

        fm.print = lambda *a, **k: None  # it prints "S3 Token -> Mel Inference..." for every clip
        # MLX keeps freed GPU memory as a cache (about 1 GB with this voice). On a 16 GB Mac that pushes
        # the other models into swap and slows speech-to-text 4x; a small cache avoids it.
        mx.set_cache_limit(256 * 1024 * 1024)
        self.ref = ref_audio
        self._lock = threading.Lock()  # a dropped draft and a new turn must not share the model at once
        self.name = "chatterbox" + (f"-{os.path.splitext(os.path.basename(ref_audio))[0]}" if ref_audio else "")

    def __call__(self, text: str) -> np.ndarray:
        kw = {"ref_audio": self.ref} if self.ref else {}
        with self._lock:
            parts = [
                np.asarray(r.audio, dtype=np.float32).reshape(-1)
                for r in self.model.generate(text=text, verbose=False, split_pattern=None, **kw)
            ]
        return trim(np.concatenate(parts)) if parts else np.zeros(0, np.float32)


class SayTTS:
    """macOS built-in voice: a zero-install baseline to compare against."""

    def __call__(self, text: str) -> np.ndarray:
        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            subprocess.run(["say", "-o", f.name, f"--data-format=LEF32@{TTS_SR}", text], check=True)
            audio, _ = sf.read(f.name, dtype="float32")
        return trim(audio)


class FillerCache:
    """Pre-rendered openers: zero TTS time when a reply starts with one."""

    def __init__(self, tts) -> None:
        # Rendering ~30 openers takes a while with a big voice, so they are saved and reused.
        name = getattr(tts, "name", type(tts).__name__)
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "voices", f"fillers_{name}.npz")
        cached = dict(np.load(path)) if os.path.exists(path) else {}
        self.clips = {}
        for f in FILLERS:
            k = norm_key(f)
            self.clips[k] = cached[k] if k in cached else tts(f)
        if set(self.clips) - set(cached):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.savez(path, **self.clips)

    def get(self, text: str) -> np.ndarray | None:
        return self.clips.get(norm_key(text))


# ---------------------------------------------------------------- audio out
class Gate:
    """Holds a turn's audio until we know the user really finished, or drops it if they didn't."""

    def __init__(self, open_now: bool = True) -> None:
        self.go = threading.Event()
        self.cancel = threading.Event()
        self.spoken: list[str] = []  # clauses that actually started playing
        if open_now:
            self.go.set()


class Speaker:
    """Plays clips in order on a background thread, so TTS of the next clause overlaps playback.
    A cancelled gate stops the current clip at once and skips the rest (barge-in)."""

    def __init__(self, enabled: bool, engine=None) -> None:
        self.enabled = enabled
        self.engine = engine  # AudioEngine: echo-cancelled duplex audio (live conversations)
        self.playing = False
        self.q: queue.Queue = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while True:
            clip, gate, text = self.q.get()
            while not gate.go.is_set() and not gate.cancel.is_set():
                time.sleep(0.005)
            if clip.size and not gate.cancel.is_set():
                gate.spoken.append(text)
                self.playing = True
                if self.engine:
                    self._play_engine(clip, gate)
                else:
                    self._play_simple(clip, gate)
                self.playing = self.engine is not None and self.engine.remaining() > 0
            self.q.task_done()

    def _play_engine(self, clip: np.ndarray, gate: Gate) -> None:
        self.engine.play(clip, TTS_SR)
        # Hand over the next clip ~50 ms before this one ends, so there is no gap between clauses.
        while self.engine.remaining() > self.engine.stream.samplerate * 0.05 and not gate.cancel.is_set():
            time.sleep(0.01)
        if gate.cancel.is_set():
            self.engine.stop()

    def _play_simple(self, clip: np.ndarray, gate: Gate) -> None:
        if self.enabled:
            sd.play(clip, TTS_SR)
        # Muted mode still takes the clip's real duration, so tests see real timing.
        end = time.perf_counter() + clip.size / TTS_SR
        while time.perf_counter() < end and not gate.cancel.is_set():
            time.sleep(0.01)
        if self.enabled:
            sd.stop() if gate.cancel.is_set() else sd.wait()

    def is_playing(self) -> bool:
        return self.playing or (self.engine is not None and self.engine.remaining() > 0)

    def say(self, clip: np.ndarray, gate: Gate, text: str = "") -> None:
        self.q.put((clip, gate, text))

    def idle(self) -> bool:
        return self.q.unfinished_tasks == 0

    def drain(self) -> None:
        self.q.join()


# ---------------------------------------------------------------- one turn
# A clause ends at . ; : or a dash followed by a space, or at ! ? , even at the very end of the stream so far.
CLAUSE_END = re.compile(r"(?:[.;:—]\s|[!?,۔؟،](?:\s|$))")


def split_ready(buf: str, first: bool, fillers: FillerCache | None) -> tuple[str | None, str]:
    """Return a speakable clause as soon as one exists. The first clause may be a single filler word."""
    min_words = 3 if first else 6
    for m in CLAUSE_END.finditer(buf):
        head = buf[: m.end()].strip()
        if first and fillers is not None and fillers.get(head) is not None:
            return head, buf[m.end():]
        if len(head.split()) >= min_words:
            return head, buf[m.end():]
    return None, buf


def turn(audio, stt, llm, tts, fillers, speaker, history, gate=None, t0=None, on_heard=None, verbose=True, on_other=None):
    """One exchange. Never touches `history`; the caller adds it once the turn is committed."""
    gate = gate or Gate()
    clk = Clock(t0)
    last_lyra = next((m["content"] for m in reversed(history) if m["role"] == "assistant"), "")
    text = stt(audio, last_lyra)
    clk.mark("stt")
    if text and VOICE is not None and VOICE.enrolled:
        ok, score = VOICE.is_you(audio)  # ~15 ms
        if not ok:
            dbg(f"not your voice ({score:.2f}): {text!r}")
            if on_other:
                on_other(text, score)
            text = ""  # treated like background noise: no reply
    if on_heard:
        on_heard(text)
    if gate.cancel.is_set() or not text:
        return None

    def speak(clause: str) -> None:
        clip = fillers.get(clause) if fillers else None
        if clip is not None:
            clk.mark("filler_used")
        else:
            clip = tts(clause)
        speaker.say(clip, gate, clause)
        spoken.append(clause)
        clk.mark("first_audio")

    # The last 10 lines of this chat are enough for a reply; older ones are in Lyra's memory recap.
    # Keeping the prompt short keeps replies fast and stays inside Groq's free token limit.
    lang = getattr(text, "lang", "en")
    msgs = [{"role": "system", "content": system_prompt(text, lang)}] + history[-10:] + [{"role": "user", "content": text}]
    buf, reply, first, spoken = "", "", True, []
    for piece in llm.stream(msgs):
        if gate.cancel.is_set():
            return None
        clk.mark("llm_first_token")
        buf += piece
        reply += piece
        if ")" in buf or buf.count("*") >= 2:
            buf = re.sub(r"\s+([,.!?])", r"\1", STAGE.sub(" ", buf)).lstrip()
        if STAGE_OPEN.search(buf):
            continue  # a "(laughs" or "*sighs" is still arriving: wait for its end before speaking
        while True:
            clause, buf = split_ready(buf, first, fillers)
            if not clause:
                break
            if CRUDE.search(clause):
                break
            speak(clause)
            first = False
        if CRUDE.search(reply):
            break
    if CRUDE.search(reply):
        dbg(f"crude reply blocked: {reply!r}")
        buf = ""
        if not gate.cancel.is_set():
            speak(CLEAN_REPLY)
        reply = " ".join(spoken)
    if buf.strip() and not gate.cancel.is_set():
        speak(buf.strip())
    if gate.cancel.is_set():
        return None

    m = clk.marks
    res = {
        "heard": text,
        "reply": re.sub(r"\s+([,.!?])", r"\1", STAGE.sub(" ", reply)).strip(),
        "stt_ms": m["stt"],
        "llm_first_token_ms": m["llm_first_token"] - m["stt"],
        "first_audio_ms": m["first_audio"],
        "filler": "filler_used" in m,
        "bot_phrase": bool(BOT_PHRASES.search(reply)),
        "brain": getattr(llm, "last_source", ""),
    }
    if verbose:
        print(f"\n  you : {text}\n  lyra: {res['reply']}")
        print(
            f"  stt {res['stt_ms']:.0f} ms | llm first token +{res['llm_first_token_ms']:.0f} ms"
            f" | first audio ready {res['first_audio_ms']:.0f} ms" + (" (instant filler)" if res["filler"] else "")
        )
    return res


# ---------------------------------------------------------------- input
def synth_question(line: str) -> np.ndarray:
    """Make a spoken test question with macOS 'say' (stands in for a person at the mic)."""
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        subprocess.run(["say", "-o", f.name, f"--data-format=LEI16@{SR_IN}", line], check=True)
        audio, _ = sf.read(f.name, dtype="float32")
    return audio


class Mic:
    """Echo-cancelled mic audio from the AudioEngine, read in 30 ms blocks with a simple energy VAD.
    Step 3 swaps in Silero VAD + a turn-detector model."""

    def __init__(self, engine, threshold: float | None) -> None:
        self.engine = engine
        self.block = int(SR_IN * BLOCK_MS / 1000)
        self.threshold = threshold or 0.004
        self.barge_threshold = max(2 * self.threshold, 0.006)
        self.last_level = 0.0
        self._buf = np.zeros(0, np.float32)

    def calibrate(self, seconds: float = 1.0) -> float:
        """Measure the room's background level and set the speech threshold just above it.
        (A fixed 0.012 missed 44% of your speech: your median speaking level is about 0.013.)"""
        levels = []
        for _ in range(int(seconds * 1000 / BLOCK_MS)):
            self.read()
            levels.append(self.last_level)
        noise = float(np.percentile(levels, 90))
        self.threshold = float(np.clip(noise * 4, 0.0025, 0.012))
        self.barge_threshold = max(2 * self.threshold, 0.006)
        return noise

    def read(self) -> tuple[np.ndarray, bool]:
        while self._buf.size < self.block:
            self._buf = np.concatenate([self._buf, self.engine.mic_q.get()])
        x, self._buf = self._buf[: self.block], self._buf[self.block:]
        self.last_level = float(np.sqrt(np.mean(x**2)))
        return x, self.last_level > self.threshold


def _words(text: str) -> list[str]:
    return re.sub(r"[^\w' ]", " ", text.lower()).split()  # \w: Urdu letters count as words too


def is_own_echo(heard: str, lyra_said: str) -> bool:
    """Safety net behind the echo canceller: a short 'you' turn that is a run of Lyra's own words,
    in her order ("sound that" from "you didn't sound that good"), is her echo. Sharing a few
    common words ("I'm just testing you") is not."""
    h, s = _words(heard), _words(lyra_said)
    if len(h) < 2 or len(h) > 8 or len(h) > len(s):  # one word ("Yeah.") is too likely to be you
        return False
    return any(s[i:i + len(h)] == h for i in range(len(s) - len(h) + 1))


class Conversation:
    def __init__(self, mic, stt, llm, tts, fillers, speaker, barge_in: bool, memory=None) -> None:
        self.mic, self.stt, self.llm, self.tts, self.fillers, self.speaker = mic, stt, llm, tts, fillers, speaker
        self.memory = memory
        self.barge_in = barge_in
        self.history: list[dict] = []
        self.last_said = ""  # what Lyra said most recently, for the echo check
        self.last_said_at = 0.0
        self.ignored_in_row = 0  # turns in a row ignored as "not your voice"
        self.turns_since_nudge = 99  # a nudge every turn sounds robotic: at most one in a few turns
        self.nudges = ["Mm-hm?", "Go on..."]

    def run(self) -> None:
        lead: list[np.ndarray] = []
        while True:
            spec = self.listen(lead)
            if not spec:
                lead = []
                continue
            res, lead = self.respond(spec)
            if res:
                self.history.append({"role": "user", "content": res["heard"]})
                if res["reply"]:
                    self.history.append({"role": "assistant", "content": res["reply"]})
                if self.memory:
                    self.memory.log("user", res["heard"])
                    self.memory.log("lyra", res["reply"])
                    self._teach(res["heard"])

    def _teach(self, heard: str) -> None:
        """'Remember that ...' is saved at once; 'Forget that ...' removes the closest match."""
        from memory import FORGET, TEACH

        if m := TEACH.match(heard.strip()):
            if self.memory.teach(m.group(1)):
                print(f"  (learned: {self.memory.profile['knowledge'][-1]['text']})")
        elif m := FORGET.match(heard.strip()):
            gone = self.memory.unteach(m.group(1))
            print(f"  (forgot: {gone})" if gone else "  (nothing matching to forget)")

    def _start_draft(self, frames, t_end):
        audio = np.concatenate(frames)
        gate, box = Gate(open_now=False), {"t_end": t_end, "audio": audio}

        def work():
            box["res"] = turn(
                audio, self.stt, self.llm, self.tts, self.fillers, self.speaker, self.history,
                gate=gate, t0=t_end, on_heard=lambda t: box.__setitem__("heard", t), verbose=False,
                on_other=lambda t, sc: box.__setitem__("other", (t, sc)),
            )

        th = threading.Thread(target=work, daemon=True)
        th.start()
        return th, gate, box

    def listen(self, lead: list[np.ndarray], max_s: float = 30):
        """Collect your turn. A draft reply starts 200 ms into each pause; it is kept only if the pause
        lasts 500 ms (or 1.5 s when your words sound unfinished), else thrown away."""
        frames, spoke, quiet_ms = list(lead), bool(lead), 0
        spec, t_end, waited_note = None, None, False
        if not lead:
            print("\n  (listening...)", flush=True)
        while len(frames) * BLOCK_MS / 1000 < max_s:
            x, loud = self.mic.read()
            frames.append(x)
            if loud:
                spoke, quiet_ms, t_end = True, 0, None
                if spec:  # you kept talking: drop the draft
                    dbg("speech resumed, draft dropped")
                    spec[1].cancel.set()
                    spec = None
                continue
            quiet_ms += BLOCK_MS
            if not spoke:
                frames = frames[-10:]  # keep a little lead-in, drop long silence
                continue
            if t_end is None:
                t_end = time.perf_counter() - quiet_ms / 1000
            if quiet_ms >= SPEC_START_MS and spec is None:
                spec = self._start_draft(frames, t_end)
                dbg("draft started")
            if quiet_ms < ENDPOINT_MS:
                continue
            heard = spec[2].get("heard")
            if heard != spec[2].get("logged"):
                dbg(f"quiet {quiet_ms} ms, heard={heard!r}")
                spec[2]["logged"] = heard
            if heard is None and quiet_ms < UNFINISHED_WAIT_MS:
                continue  # transcript not ready yet
            echo = heard and time.perf_counter() - self.last_said_at < 3 and is_own_echo(heard, self.last_said)
            if heard is not None and (not heard.strip() or echo):  # only noise, or Lyra's own voice
                if echo:
                    print(f"  (ignored \"{heard}\": that was Lyra's own voice)", flush=True)
                elif spec[2].get("other"):
                    t, sc = spec[2]["other"]
                    print(f"  (ignored \"{t}\": not your voice, match {sc:.2f})", flush=True)
                    VOICE.save_ignored(spec[2]["audio"], t, sc)
                    self.ignored_in_row += 1
                    if self.ignored_in_row == 2:
                        print("  (Was that you? After this chat run: python voiceprint.py add-ignored)", flush=True)
                spec[1].cancel.set()
                spec, spoke, frames = None, False, frames[-10:]
                continue
            if heard and sounds_unfinished(heard) and quiet_ms < UNFINISHED_WAIT_MS:
                if not waited_note:
                    print(f"  (\"{heard}\" sounds unfinished, giving you a moment...)", flush=True)
                    waited_note = True
                continue
            break
        if not spec:
            return None
        th, gate, box = spec
        box["open_ms"] = (time.perf_counter() - box["t_end"]) * 1000
        heard = box.get("heard")
        self.turns_since_nudge += 1
        if heard and sounds_unfinished(heard) and self.turns_since_nudge >= 4:
            # You trailed off and went quiet: a soft "Mm-hm?" invites you on, like a person would.
            # Only now and then; otherwise she just answers what you said so far.
            self.turns_since_nudge = 0
            word = self.nudges[0]
            self.nudges.reverse()  # alternate "Mm-hm?" and "Go on..."
            gate.cancel.set()
            nudge = Gate()
            clip = self.fillers.get(word) if self.fillers else None
            self.speaker.say(clip if clip is not None else self.tts(word), nudge, word)
            # A fresh box: the cancelled draft thread finishes later and would overwrite box["res"]
            # with None, which dropped your words from the conversation.
            done = {"heard": heard, "open_ms": box["open_ms"],
                    "res": {"heard": heard, "reply": word, "first_audio_ms": box["open_ms"], "nudge": True}}
            return threading.Thread(target=lambda: None), nudge, done
        gate.go.set()  # you finished: let the audio play
        return spec

    def respond(self, spec):
        """Play the reply while still listening. If you talk over Lyra, she stops and listens."""
        th, gate, box = spec
        self.ignored_in_row = 0  # she's answering: it was you
        recent: list[np.ndarray] = []
        loud_run = checked_at = 0
        ignored_note = False
        need = BARGE_IN_MS // BLOCK_MS
        while th.is_alive() or not self.speaker.idle():
            x, loud = self.mic.read()
            recent = (recent + [x])[-50:]  # 1.5 s: enough to check who is talking over her
            if self.barge_in and self.speaker.is_playing():
                # Cutting in needs a clearly louder voice than starting a turn, so leftover echo can't do it.
                loud_run = loud_run + 1 if self.mic.last_level > self.mic.barge_threshold else 0
                if loud_run == 0:
                    checked_at = 0
                if loud_run >= need and VOICE is not None and VOICE.enrolled and loud_run >= checked_at + need:
                    # Only you can cut her off: check the voice of what's being said over her (0.3 s is
                    # enough: in tests 95% of your snippets passed, 1% of other voices). Not you yet?
                    # Keep talking and check again as more speech comes in.
                    checked_at = loud_run
                    score = VOICE.score(np.concatenate(recent[-(loud_run + 2):]))
                    if score < 0.20:
                        if loud_run * BLOCK_MS >= 1200 and not ignored_note:
                            print(f"  (someone else is talking, match {score:.2f}; Lyra carries on)", flush=True)
                            ignored_note = True
                        continue
                if loud_run >= need and (VOICE is None or not VOICE.enrolled or loud_run == checked_at):
                    gate.cancel.set()
                    said = " ".join(gate.spoken)
                    self.last_said, self.last_said_at = said, time.perf_counter()
                    heard = box.get("heard", "")
                    print(f"\n  you : {heard}\n  lyra: {said} — (you cut in, Lyra stopped)")
                    reply = f"{said} —" if said else ""
                    return {"heard": heard, "reply": reply, "interrupted": True}, recent[-(loud_run + 5):]
            else:
                loud_run = 0
        self.last_said, self.last_said_at = " ".join(gate.spoken), time.perf_counter()
        res = box.get("res")
        if res:
            started = max(res["first_audio_ms"], box["open_ms"])
            print(f"\n  you : {res['heard']}\n  lyra: {res['reply']}")
            brain = f" ({res['brain']} brain)" if res.get("brain") else ""
            print(f"  Lyra started speaking {started:.0f} ms after you stopped{brain}")
        return res, []


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stt", choices=["local", "groq"], default="local")
    # Multilingual small Whisper: hears English and Urdu, ~0.3 s a turn, as accurate in English as small.en
    # on your recordings (9.8% vs 10.7% word errors). large-v3-turbo took 1.3 s: too slow to feel live.
    ap.add_argument("--stt-model", default="mlx-community/whisper-small-mlx")
    ap.add_argument("--llm", choices=["auto", "smart", "ollama", "groq"], default="auto",
                    help="auto: smart if a Groq key is set, else ollama. smart: Groq + local backup")
    ap.add_argument("--model", default=None, help="ollama: llama3.2:3b / llama3.1:8b; groq: llama-3.3-70b-versatile")
    ap.add_argument("--tts", choices=["chatterbox", "kokoro", "say"], default="chatterbox",
                    help="chatterbox: most human (default). kokoro: fastest")
    ap.add_argument("--voice-ref", default=None, help="chatterbox: a 10-30 s .wav of a voice to speak in (with consent)")
    ap.add_argument("--no-fillers", action="store_true")
    ap.add_argument("--no-barge-in", action="store_true", help="don't stop when you talk over Lyra")
    ap.add_argument("--no-aec", action="store_true", help="turn off echo cancellation (to compare)")
    ap.add_argument("--mic-threshold", type=float, default=None, help="speech level; default: measured from your room at start")
    ap.add_argument("--bench", action="store_true", help="timed runs on test sentences, no mic")
    ap.add_argument("--mute", action="store_true", help="don't play audio (bench only)")
    ap.add_argument("--json", default=None, help="write bench results here")
    ap.add_argument("--no-memory", action="store_true", help="don't remember or learn (a fresh Lyra)")
    ap.add_argument("--anyone", action="store_true", help="answer any voice, not only yours")
    ap.add_argument("--urdu-voice", default="hf_alpha", help="Kokoro Hindi voice for Urdu: hf_alpha, hf_beta (women), hm_omega, hm_psi (men)")
    a = ap.parse_args()

    if (a.llm == "groq" or a.stt == "groq") and not os.environ.get("GROQ_API_KEY"):
        sys.exit("Put your Groq key in .env first: GROQ_API_KEY=gsk_... (free key from console.groq.com).")

    if a.llm == "auto":
        a.llm = "smart" if os.environ.get("GROQ_API_KEY") else "ollama"
    groq_model = "qwen/qwen3.8-27b"  # best free Groq model in our tests (Dec 2026): ~150 ms, natural, no made-up memories
    model = a.model or {"ollama": "llama3.2:3b", "groq": groq_model, "smart": groq_model}[a.llm]
    print(f"Loading: stt={a.stt} llm={a.llm}:{model} tts={a.tts} ...", flush=True)
    t = time.perf_counter()
    stt = LocalSTT(a.stt_model) if a.stt == "local" else GroqSTT()
    llm = {"ollama": lambda: OllamaLLM(model), "groq": lambda: GroqLLM(model),
           "smart": lambda: SmartLLM(model, "llama3.2:3b")}[a.llm]()
    tts = {"chatterbox": lambda: ChatterboxTTS(a.voice_ref), "kokoro": KokoroTTS, "say": SayTTS}[a.tts]()
    if a.tts != "say":  # macOS "say" has no Urdu voice
        tts = BilingualTTS(tts, UrduTTS(a.urdu_voice, getattr(tts, "model", None) if a.tts == "kokoro" else None))
    fillers = None if a.no_fillers else FillerCache(tts)
    speaker = Speaker(enabled=not a.mute)

    memory = None
    if not a.bench and not a.no_memory:
        from memory import Memory

        global MEMORY_TEXT, MEMORY
        memory = MEMORY = Memory()
        if memory.catch_up(llm):
            print("Learned from a conversation that wasn't saved properly last time.")
        MEMORY_TEXT = memory.prompt()
        print(
            f"Memory: {len(memory.profile['facts'])} things about you, {len(memory.profile['knowledge'])} things you taught her"
            " (python memory.py to see them)"
        )

    if not a.bench and not a.anyone:
        global VOICE
        from voiceprint import Voiceprint

        VOICE = Voiceprint()
        print("Voice: answering only you" if VOICE.enrolled
              else "Voice: answering anyone (run python voiceprint.py enroll to make it answer only you)")

    # Warm-up with the real persona prompt, so the first turn pays no cold start.
    stt(synth_question("Hello there."))
    for _ in llm.stream([{"role": "system", "content": system_prompt()}, {"role": "user", "content": "Hi!"}]):
        pass
    if isinstance(llm, SmartLLM):  # the backup must be warm too, or a fallback would be slow
        for _ in llm.local.stream([{"role": "system", "content": system_prompt()}, {"role": "user", "content": "Hi!"}]):
            pass
    tts("Hi there.")
    if isinstance(tts, BilingualTTS):
        tts("جی، ٹھیک ہے۔")
        if isinstance(stt, LocalSTT) and stt.multilingual:
            stt.language(synth_question("Hello there."))
    print(f"Ready in {time.perf_counter() - t:.1f} s (models loaded and warm)\n", flush=True)

    if a.bench:
        history: list[dict] = []
        results = []
        for line in TEST_LINES:
            res = turn(synth_question(line), stt, llm, tts, fillers, speaker, history)
            history.extend([{"role": "user", "content": res["heard"]}, {"role": "assistant", "content": res["reply"]}])
            # In mic mode the reply starts SPEC_START_MS into the pause and may only play at ENDPOINT_MS.
            res["mic_mode_ms"] = max(SPEC_START_MS + res["first_audio_ms"], ENDPOINT_MS)
            results.append(res)
            speaker.drain()
        for key, label in (("first_audio_ms", "first audio ready"), ("mic_mode_ms", "heard in mic mode")):
            v = [r[key] for r in results]
            print(f"\n{label:18s}: median {statistics.median(v):.0f} ms, best {min(v):.0f} ms, worst {max(v):.0f} ms", end="")
        print()
        for k in ("stt_ms", "llm_first_token_ms"):
            print(f"  {k:20s} median {statistics.median(r[k] for r in results):.0f} ms")
        print(f"  replies opening with an instant filler: {sum(r['filler'] for r in results)} / {len(results)}")
        if a.json:
            with open(a.json, "w") as f:
                json.dump({"config": vars(a) | {"model": model}, "results": results}, f, indent=2)
        return

    from audio_engine import AudioEngine

    engine = AudioEngine(echo_cancellation=not a.no_aec)
    speaker = Speaker(enabled=True, engine=engine)
    print(
        f"Echo cancellation {'ON' if not a.no_aec else 'OFF'} (audio delay {engine.delay_ms} ms)."
        f" Barge-in {'ON' if not a.no_barge_in else 'OFF'}."
    )
    mic = Mic(engine, a.mic_threshold)
    if a.mic_threshold is None:
        print("Measuring your room for 1 second, stay quiet...", flush=True)
        noise = mic.calibrate()
        print(f"Room noise {noise:.4f} -> speech threshold {mic.threshold:.4f}, cut-in threshold {mic.barge_threshold:.4f}")
    convo = Conversation(mic, stt, llm, tts, fillers, speaker, barge_in=not a.no_barge_in, memory=memory)
    # A short greeting also lets the echo canceller learn the room before you start talking.
    hello = "Hey, good to hear you again!" if MEMORY_TEXT else "Hey! I'm here."
    gate = Gate()
    speaker.say(tts(hello), gate, hello)
    speaker.drain()
    while engine.remaining():
        time.sleep(0.01)
    convo.last_said, convo.last_said_at = hello, time.perf_counter()
    while not engine.mic_q.empty():  # drop mic audio from before the conversation starts
        engine.mic_q.get_nowait()
    print(f"  lyra: {hello}")
    try:
        convo.run()
    except KeyboardInterrupt:
        print("\nBye!")
    finally:
        if engine.glitches:
            print(f"(audio glitches: {engine.underflows} speaker, {engine.overflows} mic)")
        if isinstance(llm, SmartLLM) and llm.fallbacks:
            print(f"(local brain answered {llm.fallbacks} time(s) when Groq was busy or slow)")
        engine.close()
    if memory:
        before = set(memory.profile["facts"])
        print("Saving what Lyra learned from this conversation...", flush=True)
        try:
            if memory.learn(llm):
                new = [f for f in memory.profile["facts"] if f not in before]
                print(f"Learned {len(new)} new thing(s)" + "".join(f"\n  + {f}" for f in new))
            else:
                print("Nothing new to remember.")
        except KeyboardInterrupt:
            print("Skipped; it will be learned at the next start.")
        except Exception as e:  # e.g. offline: the conversation is saved and learned next time
            print(f"Couldn't learn now ({type(e).__name__}); it will be learned at the next start.")


if __name__ == "__main__":
    try:
        main()
    finally:
        # Model libraries leave background threads that can keep Python alive after "Bye!".
        # Everything is saved by now, so leave for sure.
        sys.stdout.flush()
        os._exit(0)
