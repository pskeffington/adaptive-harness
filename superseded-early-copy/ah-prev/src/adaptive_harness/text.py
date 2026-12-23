import hashlib
import math
import re

STOPWORDS = frozenset(
    "the a an and or of to in on for with by from is are be this that it as at into than then was were has have "
    "will would can could should its their there which what when who how all any each".split()
)
TOKEN_RE = re.compile(r"[a-z0-9]+")


def approx_tokens(text: str) -> int:
    return math.ceil(len(text) / 4) if text else 0


def terms(text: str) -> list:
    return [token for token in TOKEN_RE.findall(text.lower()) if len(token) > 2 and token not in STOPWORDS]


def term_set(text: str) -> frozenset:
    return frozenset(terms(text))


def short_hash(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:16]


def stable_seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256(repr(parts).encode("utf-8")).digest()[:8], "big")
