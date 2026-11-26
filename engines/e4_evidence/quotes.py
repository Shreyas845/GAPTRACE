"""Quote verification against canonical text (Addendum 3 C3, amended by Addendum 4 D3).

Both the quote and the canonical text are normalised for typography only: Unicode NFKC
(which also splits ligatures such as "ﬁ"), hyphen and dash variants to "-", soft hyphens
removed, and every run of whitespace collapsed to one space. A hyphen at a line break inside
a word ("in-" newline "put") is a soft hyphen made visible: a quote may leave it out
("input") or keep it ("in-put"); a hyphen inside a line is never dropped. Nothing else is
forgiven: case, other punctuation, missing or edited words and paraphrase all fail. The
returned offsets cover the original canonical text, so the stored quote is always
canonical_text[start:end], never the LLM's string.
"""

from __future__ import annotations

import unicodedata

MATCHER_VERSION = "m3"  # m1 whitespace (C3); m2 + typography (D3); m3 + line-break
# hyphens treated as soft hyphens (D-126)

DASHES = frozenset("‐‑‒–—―−⁃﹘﹣－")
SOFT_HYPHEN = "­"


def _fold(ch: str) -> str:
    """The typographic normal form of one character (possibly empty or several chars)."""
    if ch == SOFT_HYPHEN:
        return ""
    folded = unicodedata.normalize("NFKC", ch)
    return "".join("-" if c in DASHES else c for c in folded)


def _normalise(text: str) -> tuple[str, list[int]]:
    """Normalised text and, for each of its characters, the original index it came from."""
    chars: list[str] = []
    index: list[int] = []
    in_space = False
    for i, original in enumerate(text):
        for ch in _fold(original):
            if ch.isspace():
                if not in_space and chars:
                    chars.append(" ")
                    index.append(i)
                in_space = True
                continue
            in_space = False
            chars.append(ch)
            index.append(i)
    while chars and chars[-1] == " ":
        chars.pop()
        index.pop()
    return "".join(chars), index


def _soft_hyphen_text(haystack: str, index: list[int], original: str
                      ) -> tuple[str, list[int], list[bool]]:
    """The normalised text with every line-break hyphen ("in-" + newline + "put") joined to
    the next word ("in-put") and flagged, so matching may keep or drop it (D-126)."""
    chars: list[str] = []
    out_index: list[int] = []
    soft: list[bool] = []
    k = 0
    while k < len(haystack):
        ch = haystack[k]
        if (ch == "-" and 0 < k and k + 2 < len(haystack) and haystack[k - 1].isalpha()
                and haystack[k + 1] == " " and haystack[k + 2].isalpha()
                and haystack[k + 2].islower()
                and "\n" in original[index[k] + 1:index[k + 2]]):
            chars.append("-")
            out_index.append(index[k])
            soft.append(True)
            k += 2  # skip the line break
            continue
        chars.append(ch)
        out_index.append(index[k])
        soft.append(False)
        k += 1
    return "".join(chars), out_index, soft


def _walk(hay: str, soft: list[bool], start: int, needle: str) -> int | None:
    """End position (exclusive) in `hay` when `needle` matches from `start`, skipping flagged
    soft hyphens that the needle leaves out; None when it does not match."""
    i, j = start, 0
    while j < len(needle):
        if i < len(hay) and hay[i] == needle[j]:
            i, j = i + 1, j + 1
        elif i < len(hay) and soft[i]:
            i += 1
        else:
            return None
    return i


def _soft_candidates(text: str, needle: str, haystack: str,
                     index: list[int]) -> list[tuple[int, int]]:
    hay, hay_index, soft = _soft_hyphen_text(haystack, index, text)
    if not any(soft):
        return []
    anchor = needle.split("-", 1)[0][:16]
    if len(anchor) < 3:
        return []
    dropped = [k for k in range(len(hay)) if not soft[k]]
    flat = "".join(hay[k] for k in dropped)
    out = []
    pos = flat.find(anchor)
    while pos != -1:
        begin = dropped[pos]
        end = _walk(hay, soft, begin, needle)
        if end is not None:
            out.append((hay_index[begin], hay_index[end - 1] + 1))
        pos = flat.find(anchor, pos + 1)
    return out


def locate_quote(text: str, quote: str,
                 hint: tuple[int, int] | None = None) -> tuple[int, int] | None:
    """(start, end) of `quote` in `text`, preferring an occurrence that starts inside
    `hint`, or None when the quote is not there."""
    needle, _ = _normalise(quote)
    if not needle:
        return None
    haystack, index = _normalise(text)
    spans: list[tuple[int, int]] = []
    position = haystack.find(needle)
    while position != -1:
        spans.append((index[position], index[position + len(needle) - 1] + 1))
        position = haystack.find(needle, position + 1)
    if not spans:
        spans = _soft_candidates(text, needle, haystack, index)
    if not spans:
        return None
    if hint is not None:
        inside = [s for s in spans if hint[0] <= s[0] < hint[1]]
        return inside[0] if inside else spans[0]
    return spans[0]
