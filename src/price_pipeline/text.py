"""Working text and offsets into the original message."""

import re

from .amounts import TECH


def project(text, mode):
    """Index every retained character by its original position, synthetic characters by None."""
    parts, loc = [], []
    last = 0
    for m in TECH.finditer(text):
        parts.append(text[last : m.start()])
        loc.extend(range(last, m.start()))
        tag = re.fullmatch(r"<([A-Z][A-Z_]*?)(?:[-_]#?\d+)?>", m[0])
        if mode == "raw" or (mode == "canon" and m[0] == "<VOICE>"):
            replacement = m[0]
        elif mode == "space":
            replacement = " "
        elif tag:
            replacement = "<" + tag[1] + ">"
        elif m[0].startswith("\\u"):
            replacement = "<ESC>"
        else:
            replacement = m[0]
        parts.append(replacement)
        loc.extend(range(m.start(), m.end()) if replacement == m[0] else [None] * len(replacement))
        last = m.end()
    parts.append(text[last:])
    loc.extend(range(last, len(text)))
    return "".join(parts), loc
