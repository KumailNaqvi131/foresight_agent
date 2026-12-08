"""Small text helpers shared by the chunker, stub models and verifier."""
from __future__ import annotations

import json
import re

STOPWORDS = set("""a an and are as at be been but by can could did do does for from had has have
how i if in into is it its may might more most no not of on or our so such than that the their
them then there these they this those to was we were what when where which while who why will
with would you your also using use used based between both each other over under about after
before during per via""".split())

NEGATIONS = {"not", "no", "never", "none", "cannot", "neither", "nor", "without", "fails",
             "failed", "lack", "lacks", "unable", "nothing", "nowhere"}

_WORD = re.compile(r"[a-z0-9][a-z0-9\-\.]*[a-z0-9]|[a-z0-9]")
_SENT = re.compile(r"(?<=[\.\!\?])\s+(?=[A-Z0-9\[\(\"'])")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def stem(w: str) -> str:
    """Very light suffix stripping so 'methods'/'method' and 'evaluated'/'evaluate' match."""
    for suf in ("ations", "ation", "ings", "ing", "ies", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            w = w[: -len(suf)]
            return w + "y" if suf == "ies" else w
    return w[:-1] if len(w) > 4 and w.endswith("e") else w


def content_words(text: str) -> list[str]:
    return [stem(w) for w in words(text) if w not in STOPWORDS and len(w) > 1]


def sentences(text: str, min_len: int = 20) -> list[str]:
    """Split into sentences; short fragments (e.g. 'Results.') are merged into the next one."""
    text = re.sub(r"\s+", " ", text).strip()
    out, carry = [], ""
    for s in _SENT.split(text):
        s = (carry + " " + s).strip() if carry else s.strip()
        if len(s) < min_len:
            carry = s
            continue
        carry = ""
        out.append(s)
    if carry and out:
        out[-1] += " " + carry
    elif carry:
        out.append(carry)
    return out


def overlap(query: str, text: str) -> float:
    """Fraction of the query's content words that appear in text."""
    q = set(content_words(query))
    if not q:
        return 0.0
    t = set(content_words(text))
    return len(q & t) / len(q)


def has_negation(text: str) -> bool:
    return bool(set(words(text)) & NEGATIONS) or "n't" in text.lower()


def extract_json(text: str):
    """Parse the first JSON object/array in a model response (tolerates code fences)."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1)
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"no JSON found in model output: {text[:200]!r}")


def truncate(text: str, max_chars: int) -> str:
    return text if len(text) <= max_chars else text[:max_chars] + " …"
