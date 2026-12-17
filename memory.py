"""Lyra's long-term memory: she learns about you from your conversations.

Everything stays on this Mac, in ./memory/ (not uploaded anywhere):

    memory/conversations/2026-12-05_0252.jsonl   every line you and Lyra said, saved as you talk
    memory/profile.json                           what she has learned: facts about you, a recap,
                                                  and knowledge you taught her

How it learns: when you quit (Ctrl+C), the LLM reads that conversation and updates the list of
facts about you (name, family, city, likes, plans, how you like to talk) and writes a two-line
recap. If Lyra was closed without that step (a crash, the terminal closed), the conversation is
learned at the next start. Learning happens outside the conversation, so it never adds lag.

How she uses it: at the start of each conversation the facts and the last recap are added to her
instructions, so she can say "How's your wife?" or "Still on tea, not coffee?".

Knowledge you teach her ("Remember that our office opens at 10", "In Urdu, shukriya means thank
you") is kept separately and can grow large. It is saved the moment you say "remember that ...",
and anything else you explained is picked up when you quit. Each turn, the pieces that match what
you just said are looked up by shared words (instant, no extra model) and given to her.
"Forget that ..." removes the closest match.

    python memory.py            show what Lyra remembers
    python memory.py --forget   erase all of it
"""

from __future__ import annotations

import difflib
import glob
import json
import os
import re
import shutil
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory")
MAX_FACTS = 60

LEARN_PROMPT = """You keep the long-term memory of Lyra, a voice companion. Below are the facts Lyra already knows about the user, then a new conversation (user's words come from speech recognition and may be misheard).

Find what is NEW in this conversation. Rules:
- Only facts the USER clearly stated about themselves or their life: name, family, home city, work, likes and dislikes, habits, plans and dates, worries, and how they like Lyra to talk.
- Never record things Lyra said about herself, guesses, or anything that looks misheard or makes no sense.
- Write each fact as one short line in third person, never "I" or "my", using the user's own words for names and places.
- Turn relative dates ("on Friday", "next week") into real dates using the conversation date.
- If the user did not say it in THIS conversation, it does not go in "new". An empty list is fine and common.
- "new": facts from this conversation that are not already known. Leave out anything already in the known facts.
- "outdated": known facts (copied exactly) that this conversation shows are now wrong, e.g. the user moved city. Usually empty.

- "name": the user's own name if they said it, exactly as they last said or spelled it (spelled letters joined into a word, latest correction wins). Otherwise "".

Also write "recap": always one or two sentences on what you talked about this time, for Lyra to remember next time. Call the user by name or "the user", never "he" or "she".
{name_note}

Reply with JSON only, all keys required: {{"name": "...", "new": ["..."], "outdated": ["..."], "recap": "..."}}

KNOWN FACTS:
{facts}

CONVERSATION (started {when}):
{transcript}"""

TAUGHT_PROMPT = """Read this conversation between a user and Lyra, a voice companion. List every piece of information the user told or explained to Lyra that she should know later: facts about their work, business, colleagues, people, places, food, how something works, word meanings, or corrections of something Lyra got wrong.

Write each as one short sentence that makes sense on its own, in third person ("the user", never "I", "my" or "our"). Skip greetings, questions, small talk, the user's name, and anything Lyra said.

Only what the user actually said. Never write what was not mentioned. Most conversations teach nothing: then reply {{"taught": []}}.

Reply with JSON only: {{"taught": ["..."]}}

CONVERSATION:
{transcript}"""


class Memory:
    def __init__(self, root: str = ROOT) -> None:
        self.root = root
        self.conv_dir = os.path.join(root, "conversations")
        os.makedirs(self.conv_dir, exist_ok=True)
        self.profile_path = os.path.join(root, "profile.json")
        self.profile = self._load()
        self.session = os.path.join(self.conv_dir, time.strftime("%Y-%m-%d_%H%M%S") + ".jsonl")

    # ---- storage
    def _load(self) -> dict:
        try:
            with open(self.profile_path) as f:
                p = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            p = {}
        p.setdefault("name", "")
        p.setdefault("facts", [])
        p.setdefault("recaps", [])  # [{"when": ..., "text": ...}], newest last
        p.setdefault("learned", [])  # conversation files already learned from
        p.setdefault("knowledge", [])  # [{"text": ..., "when": ...}] things you taught her
        return p

    def _save(self) -> None:
        tmp = self.profile_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.profile, f, indent=2, ensure_ascii=False)
        os.replace(tmp, self.profile_path)  # never leaves a half-written profile

    def log(self, role: str, text: str) -> None:
        """Save one line of the conversation the moment it is said."""
        if not text.strip():
            return
        with open(self.session, "a") as f:
            f.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M"), "role": role, "text": text}) + "\n")

    # ---- recall
    def prompt(self) -> str:
        """Extra instructions with what Lyra remembers, or "" on the very first chat."""
        facts, recaps = self.profile["facts"], self.profile["recaps"][-2:]
        if not facts and not recaps and not self.profile["name"]:
            return ""
        out = f"\n\nThe user's name is {self.profile['name']}." if self.profile["name"] else ""
        out += "\n\nWhat you remember about the user from earlier conversations (oldest first; if two disagree, the later one is current. Bring it up naturally when it fits, like a friend would; never recite it as a list):"
        out += "".join(f"\n- {f}" for f in facts)
        for r in recaps:
            out += f"\nLast time ({r['when']}): {r['text']}"
        return out

    # ---- knowledge you teach her
    def fix_name(self, text: str) -> str:
        """Near-misses of the user's name ("Jon" for "John") are mishearings: correct them."""
        for real in self.profile["name"].split():
            text = re.sub(
                r"\b[A-Z][a-z']+\b",
                lambda m: real if m.group(0) != real and abs(len(m.group(0)) - len(real)) <= 1 and difflib.SequenceMatcher(None, m.group(0).lower(), real.lower()).ratio() >= 0.75 else m.group(0),
                text,
            )
        return text

    def teach(self, text: str) -> bool:
        """Save one piece of knowledge now. Returns False if she already knew it."""
        text = self.fix_name(_third_person(text.strip().rstrip("."))) + "."
        if len(_terms(text)) < 2 or any(_key(k["text"]) == _key(text) for k in self.profile["knowledge"]):
            return False
        self.profile["knowledge"].append({"text": text[0].upper() + text[1:], "when": time.strftime("%Y-%m-%d")})
        self._save()
        return True

    def unteach(self, text: str) -> str | None:
        """Remove the piece of knowledge that best matches `text` ("forget that ...")."""
        best = self._ranked(text, 1, min_score=0.5)
        if not best:
            return None
        self.profile["knowledge"].remove(best[0])
        self._save()
        return best[0]["text"]

    def _ranked(self, query: str, k: int, min_score: float = 0.0) -> list[dict]:
        q = _terms(query)
        if not q:
            return []
        scored = []
        for item in self.profile["knowledge"]:
            t = _terms(item["text"])
            score = len(q & t) / max(1, min(len(q), len(t)))
            if score > min_score:
                scored.append((score, item))
        scored.sort(key=lambda x: -x[0])
        return [item for _, item in scored[:k]]

    def recall(self, query: str) -> str:
        """Knowledge relevant to what you just said, for this turn's instructions."""
        items = self.profile["knowledge"]
        if not items:
            return ""
        if sum(len(i["text"]) for i in items) > 1500:  # too much to send every turn: pick the matches
            items = self._ranked(query, 6, min_score=0.0)
        if not items:
            return ""
        return "\n\nThings the user has taught you (trust these over what you thought you knew; use them when they fit):" + "".join(
            f"\n- {i['text']}" for i in items
        )

    # ---- learning
    def learn(self, llm, path: str | None = None) -> bool:
        """Read one saved conversation and update the facts. Returns True if anything was learned."""
        path = path or self.session
        name = os.path.basename(path)
        if name in self.profile["learned"] or not os.path.exists(path):
            return False
        lines = [json.loads(l) for l in open(path) if l.strip()]
        users = [l for l in lines if l["role"] == "user"]
        if len(users) < 2:  # nothing worth learning; don't keep retrying it
            self.profile["learned"].append(name)
            self._save()
            return False
        # A user line Lyra answered with "Sorry, what was that?" was misheard: don't learn from it.
        unclear = re.compile(r"what was that|didn't catch|did you mean|what do you mean", re.I)
        kept = []
        for i, l in enumerate(lines):
            nxt = lines[i + 1] if i + 1 < len(lines) else None
            if l["role"] == "user" and nxt and nxt["role"] == "lyra" and unclear.search(nxt["text"]):
                continue
            kept.append(l)
        transcript = "\n".join(f"{'User' if l['role'] == 'user' else 'Lyra'}: {l['text']}" for l in kept)
        found = _name_from(l["text"] for l in kept if l["role"] == "user")
        if found:
            self.profile["name"] = found
        name_note = (f"The user's name is {self.profile['name']}. Speech recognition may have misheard it as something else; "
                     "always write it correctly.") if self.profile["name"] else ""
        prompt = LEARN_PROMPT.format(
            name_note=name_note,
            facts="\n".join(f"- {f}" for f in self.profile["facts"]) or "(none yet)",
            when=time.strftime("%A %-d %B %Y, %H:%M", time.strptime(lines[0]["t"], "%Y-%m-%d %H:%M")),
            transcript=transcript[-7000:],
        )
        raw = "".join(llm.stream([{"role": "user", "content": prompt}], max_tokens=800, temperature=0.2, json_mode=True))
        data = _parse_json(raw)
        if data is None:
            return False  # try again next start
        # Small models copy examples and invent "facts". Keep only what is built from words you said.
        said = _terms(_join_spelled(" ".join(l["text"] for l in kept if l["role"] == "user")))
        grounded = lambda t: _grounded(t, said)
        nm = found or str(data.get("name", "")).strip().strip(".")
        if nm and not found and _terms(_join_spelled(nm)) and _terms(_join_spelled(nm)) <= said:
            self.profile["name"] = " ".join(w.capitalize() for w in _join_spelled(nm).split())
        name_words = _terms(self.profile["name"]) | _terms(_join_spelled(nm))
        grounded = lambda t: _grounded(t, said) and not (_terms(t) - {"user"}) <= name_words
        # The model only proposes changes; the merge happens here, so a bad answer can't wipe memory.
        key = lambda f: re.sub(r"[^a-z0-9]", "", f.lower())
        outdated = {key(str(f)) for f in data.get("outdated", []) if str(f).strip()}
        facts = [f for f in self.profile["facts"] if key(f) not in outdated]
        for f in data.get("new", []):
            f = str(f).strip()
            f = self.fix_name(f)
            if f and grounded(f) and key(f) not in {key(x) for x in facts}:
                facts.append(f)
        self.profile["facts"] = facts[-MAX_FACTS:]  # oldest drop off first
        taught = _parse_json("".join(llm.stream(
            [{"role": "user", "content": TAUGHT_PROMPT.format(transcript="\n".join(
                f"{'User' if l['role'] == 'user' else 'Lyra'}: {l['text']}" for l in kept)[-7000:])}],
            max_tokens=500, temperature=0.2, json_mode=True,
        ))) or {}
        for t in taught.get("taught", []) or []:
            if isinstance(t, str) and grounded(t) and not self._ranked(t, 1, min_score=0.8):  # skip near-duplicates
                self.teach(t)
        recap = self.fix_name(str(data.get("recap", "")).strip())
        if recap:
            self.profile["recaps"] = (self.profile["recaps"] + [{"when": lines[0]["t"], "text": recap}])[-10:]
        self.profile["learned"].append(name)
        self._save()
        return True

    def catch_up(self, llm) -> int:
        """Learn from earlier conversations that never got learned (e.g. Lyra crashed)."""
        n = 0
        for path in sorted(glob.glob(os.path.join(self.conv_dir, "*.jsonl"))):
            if path != self.session and os.path.basename(path) not in self.profile["learned"]:
                n += self.learn(llm, path)
        return n

    def forget(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)


STOP = set(
    "a an the and or but so of to in on at for with by from is are was were be been am i you he she it we they "
    "my your his her its our their me him them this that these those there here what which who how when where "
    "do does did have has had not no yes just very really about as if than then too also can could will would "
    "should please remember learn note forget lyra hey okay ok".split()
)


def _terms(text: str) -> set[str]:
    words = re.sub(r"[^a-z0-9' ]", " ", text.lower()).split()
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in STOP and len(w) > 1}


def _third_person(text: str) -> str:
    """'our office opens at 10' -> "the user's office opens at 10", so Lyra never reads it as hers."""
    for pat, rep_ in ((r"\bI'm\b", "the user is"), (r"\bI am\b", "the user is"), (r"\bI've\b", "the user has"),
                      (r"\b(?:my|our)\b", "the user's"), (r"\b(?:I|we)\b", "the user"), (r"\b(?:me|us)\b", "the user"),
                      (r"\bmine\b", "the user's")):
        text = re.sub(pat, rep_, text, flags=re.I)
    return text


NEGATIVE = re.compile(r"\bnot (?:mentioned|specified|explained|known|stated|given|said)\b|\bunknown\b|\bno information\b", re.I)


def _join_spelled(text: str) -> str:
    """'J-O-H-N' or 'J O H N' spelled out letter by letter -> 'JOHN'."""
    text = re.sub(r"\b(?:[A-Za-z][-.]\s?){2,}[A-Za-z]\b", lambda m: re.sub(r"[-.\s]", "", m.group(0)), text)
    return re.sub(r"\b(?:[A-Z] ){2,}[A-Z]\b", lambda m: m.group(0).replace(" ", ""), text)


NAMING = re.compile(r"\b(?:my name is|my name's|name is|call me|i'm called|i am called)\s+(.+)", re.I)
NOT_NAME = {"No", "Man", "Dude", "Yeah", "Yes", "Okay", "Ok", "Lyra", "Hey", "Just", "Please", "It", "Is", "My", "Name", "The"}


def _name_from(user_lines) -> str:
    """The user's name, from what they said: spelled-out letters win ("J-O-H-N S-M-I-T-H" -> John Smith),
    then "my name is X" / "call me X". The latest mention wins, since people correct a misheard name."""
    best = ""
    for line in user_lines:
        line = _join_spelled(line)
        spelled = [w for w in re.findall(r"\b[A-Z]{3,}\b", line) if w.capitalize() not in NOT_NAME]
        if spelled:
            best = " ".join(w.capitalize() for w in dict.fromkeys(spelled))
            continue
        m = NAMING.search(line)
        if m:
            words = [w for w in re.findall(r"[A-Z][a-z']+", m.group(1)) if w not in NOT_NAME][:2]
            if words:
                best = " ".join(words)
    return best


def _grounded(text: str, said: set[str]) -> bool:
    """True if most of the item's words came from the user. 'Lives in Lahore.' when Lahore was never
    said is dropped; so is 'The user's wife's name is not mentioned.'."""
    if NEGATIVE.search(text) or re.search(r"\bnamed?\b", text, re.I):  # the name has its own slot
        return False
    t = _terms(text) - {"user", "name", "lyra"}
    return bool(t) and len(t & said) / len(t) >= 0.6


def _key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


# "Remember that ...", "Lyra, learn this: ...", "Please note that ...", "Keep in mind ..."
TEACH = re.compile(
    r"^(?:(?:hey\s+)?lyra[,.!]?\s+)?(?:please\s+)?(?:remember|learn|note|keep in mind)(?:\s+(?:that|this))?[:,]?\s+(.{8,})$",
    re.I,
)
FORGET = re.compile(r"^(?:(?:hey\s+)?lyra[,.!]?\s+)?(?:please\s+)?forget(?:\s+(?:that|about))?[:,]?\s+(.{4,})$", re.I)


def _parse_json(raw: str) -> dict | None:
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return d if isinstance(d, dict) else None


if __name__ == "__main__":
    mem = Memory()
    if "--forget" in sys.argv:
        if input("Erase everything Lyra remembers about you? Type yes: ").strip().lower() == "yes":
            mem.forget()
            print("Done. Lyra's memory is empty.")
        else:
            print("Nothing erased.")
    else:
        p = mem.profile
        print(f"Name: {p['name'] or '(not known yet)'}")
        print(f"Facts ({len(p['facts'])}):")
        for f in p["facts"]:
            print(f"  - {f}")
        print(f"Knowledge you taught her ({len(p['knowledge'])}):")
        for k in p["knowledge"]:
            print(f"  - {k['text']}  ({k['when']})")
        for r in p["recaps"][-3:]:
            print(f"Recap {r['when']}: {r['text']}")
        convs = glob.glob(os.path.join(mem.conv_dir, "*.jsonl"))
        print(f"\n{len(convs)} conversations saved in {mem.conv_dir}")
