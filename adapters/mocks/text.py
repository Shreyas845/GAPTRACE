import re

_STOPWORDS = frozenset(
    "the and for with that this from are was were its their into than then such each "
    "which while would could should our your has have had not but all any can will "
    "use used using over under only also more most less what when where who how".split())


def content_tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower())
            if len(t) >= 3 and t not in _STOPWORDS}


def overlap(query: str, text: str) -> float:
    """Share of the query's content words that appear in the text."""
    q = content_tokens(query)
    return len(q & content_tokens(text)) / len(q) if q else 0.0
