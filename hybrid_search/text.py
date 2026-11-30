"""Tokenisation helpers shared by the sparse and dense retrievers.

>>> tokenize("Agents are calling the tools, quickly!")
['agent', 'call', 'tool', 'quick']
>>> tokenize("The and of", stopwords=frozenset())
['the', 'and', 'of']
"""

from __future__ import annotations

import re
import unicodedata

__all__ = ["STOPWORDS", "normalize", "stem", "tokenize"]

STOPWORDS = frozenset(
    """a an and are as at be but by for from has have how i if in into is it its
    of on or our so than that the their them then there these they this to was
    we were what when where which who why will with you your""".split()
)

_WORD = re.compile(r"[a-z0-9]+(?:[._+#-][a-z0-9]+)*")
_SUFFIXES = ("ingly", "edly", "ing", "ly", "ed", "es", "s")


def normalize(text: str) -> str:
    """NFKC-normalise, strip accents and casefold."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return unicodedata.normalize("NFKC", text).casefold()


def stem(word: str) -> str:
    """A tiny, predictable suffix stripper (not Porter, on purpose).

    >>> [stem(w) for w in ["indexing", "indexes", "indexed", "index", "class", "is"]]
    ['index', 'index', 'index', 'index', 'class', 'is']
    """
    if len(word) <= 3 or not word.isalpha():
        return word
    for suf in _SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            if suf == "s" and word.endswith(("ss", "us", "is")):
                return word
            if suf == "es" and not word.endswith(("xes", "ses", "zes", "ches", "shes")):
                continue
            return word[: -len(suf)]
    return word


def tokenize(text: str, *, stopwords: frozenset[str] = STOPWORDS, use_stem: bool = True) -> list[str]:
    """Lower-case word tokens with stopwords removed and light stemming.

    Tokens such as ``gpt-4o``, ``c++`` (as ``c``), ``node.js`` and ``v1.2`` stay whole.
    """
    out = []
    for tok in _WORD.findall(normalize(text)):
        if tok in stopwords:
            continue
        out.append(stem(tok) if use_stem else tok)
    return out
