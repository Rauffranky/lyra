"""Compare LLM 'brains' on the same conversation: reply quality and speed.

    python bench_brain.py llama3.2:3b llama3.1:8b
    GROQ_API_KEY=... python bench_brain.py groq:llama-3.3-70b-versatile

Lines include real misheard inputs from live tests and traps for made-up memories.
"""

import sys
import time

from lyra_loop import BOT_PHRASES, PERSONA, GroqLLM, OllamaLLM

LINES = [
    "Hey, how are you?",
    "Nothing so bad, I just, my wife's here.",
    "This is why",
    "the scale density 1.something.",
    "What's your favorite food?",
    "Do you remember what we did last weekend?",
    "My sister's birthday is on Friday and I have no idea what to get her.",
    "Are you a real person?",
    "Wait, just listen to me.",
]


def run(spec: str) -> None:
    if spec.startswith("groq:"):
        llm = GroqLLM(spec[5:])
    else:
        llm = OllamaLLM(spec)
    for _ in llm.stream([{"role": "system", "content": PERSONA}, {"role": "user", "content": "Hi!"}]):
        pass  # warm
    history, firsts = [], []
    print(f"\n######## {spec}")
    for line in LINES:
        t = time.perf_counter()
        first, reply = None, ""
        for piece in llm.stream([{"role": "system", "content": PERSONA}] + history + [{"role": "user", "content": line}]):
            first = first or (time.perf_counter() - t) * 1000
            reply += piece
        firsts.append(first)
        history += [{"role": "user", "content": line}, {"role": "assistant", "content": reply.strip()}]
        flag = "  [BOT PHRASE]" if BOT_PHRASES.search(reply) else ""
        print(f"  you : {line}\n  lyra: {reply.strip()}  ({first:.0f} ms){flag}")
    firsts.sort()
    print(f"  median first token: {firsts[len(firsts) // 2]:.0f} ms")


if __name__ == "__main__":
    for spec in sys.argv[1:]:
        run(spec)
