"""Quote verification against canonical text (Addendum 3 C3).

A quote is found when it equals a stretch of the canonical text after collapsing every run
of whitespace to one space; nothing else is forgiven (case, punctuation, hyphenation,
paraphrase). The returned offsets cover the original canonical text, so the stored quote is
always canonical_text[start:end].
"""

from __future__ import annotations


def _normalise(text: str) -> tuple[str, list[int]]:
    """Whitespace-collapsed text and, for each of its characters, the original index."""
    chars: list[str] = []
    index: list[int] = []
    in_space = False
    for i, ch in enumerate(text):
        if ch.isspace():
            if not in_space and chars:
                chars.append(" ")
                index.append(i)
            in_space = True
            continue
        in_space = False
        chars.append(ch)
        index.append(i)
    return "".join(chars), index


def locate_quote(text: str, quote: str,
                 hint: tuple[int, int] | None = None) -> tuple[int, int] | None:
    """(start, end) of `quote` in `text`, preferring an occurrence that starts inside
    `hint`, or None when the quote is not there."""
    needle, _ = _normalise(quote.strip())
    if not needle:
        return None
    haystack, index = _normalise(text)
    candidates = []
    position = haystack.find(needle)
    while position != -1:
        candidates.append(position)
        position = haystack.find(needle, position + 1)
    if not candidates:
        return None
    chosen = candidates[0]
    if hint is not None:
        inside = [p for p in candidates if hint[0] <= index[p] < hint[1]]
        chosen = inside[0] if inside else chosen
    start = index[chosen]
    end = index[chosen + len(needle) - 1] + 1
    return start, end
