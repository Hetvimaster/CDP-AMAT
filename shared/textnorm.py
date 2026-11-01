"""shared/textnorm.py - the ONE text normaliser. Parser, indexer and quote verifier must all use it."""
import re
import unicodedata

_INVISIBLE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
_WS = re.compile(r"\s+")


def normalize_text(s: str) -> str:
    """NFKC, drop invisible chars, collapse all whitespace to single spaces."""
    s = unicodedata.normalize("NFKC", s)
    s = _INVISIBLE.sub("", s)
    return _WS.sub(" ", s).strip()


def squash(s: str) -> str:
    """Lower-case, no whitespace at all. For tolerant quote matching, because the PDFs
    sometimes drop spaces ('saidto', 'ischallenged')."""
    return _WS.sub("", normalize_text(s)).lower()