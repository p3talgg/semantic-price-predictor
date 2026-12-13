"""Generate candidate spans from text only. Gold is joined after enumeration."""

import unicodedata
from collections import Counter
from dataclasses import dataclass

import numpy as np
from tokenizers import Tokenizer

from src.common import MODELS, NONE, TECH, rows


@dataclass
class Example:
    windows: list
    spans: np.ndarray  # window index, first token, last token, text group
    target: int  # -1 unreachable, 0 NONE, 1..K answer text
    strings: list
    origins: list
    nstrings: int

    @property
    def cost(self):
        return max(map(len, self.windows)), len(self.windows)


def encode_turn(tok, s):
    # Keep original whitespace. Separate consecutive punctuation, e.g. "руб.,".
    ids, offsets = [], []
    last = 0
    for i in range(1, len(s) + 1):
        if i == len(s) or (
            unicodedata.category(s[i - 1])[0] == "P" and unicodedata.category(s[i])[0] == "P"
        ):
            part = tok.encode(s[last:i], add_special_tokens=False)
            ids.extend(part.ids)
            offsets.extend((a + last, b + last) for a, b in part.offsets)
            last = i
    return ids, offsets


def spans(text, offsets):
    """Report each physical interval once, including multi-byte character tokens."""
    masks = [m.span() for m in TECH.finditer(text)]
    seen = set()
    for i, (a0, _) in enumerate(offsets):
        if i and offsets[i - 1][0] == a0:
            continue
        a = a0
        while a < len(text) and text[a].isspace():
            a += 1
        if a >= offsets[i][1]:
            continue
        for j in range(i, min(len(offsets), i + 12)):
            b = offsets[j][1]
            if j + 1 < len(offsets) and offsets[j + 1][1] == b:
                continue
            while b > a and text[b - 1].isspace():
                b -= 1
            if b <= a or b <= offsets[j][0] or b - a > 48 or (a, b) in seen:
                continue
            if any(lo < b and hi > a for lo, hi in masks) or text[a:b] == NONE:
                continue
            seen.add((a, b))
            yield i, j, a, b


def build(tok, row, keep):
    cls, sep = tok.token_to_id("[CLS]"), tok.token_to_id("[SEP]")
    prefix = [cls] + tok.encode(row["vertical"], add_special_tokens=False).ids + [sep]
    body, roles, positions = [], [], []
    for k, (role, text, raw, loc) in enumerate(row["turns"]):
        ids, offsets = encode_turn(tok, text)
        code = tok.token_to_id(role)
        start = len(body) + 1
        body.extend([code] + ids + [sep])
        roles.extend([None] + [code] * len(ids) + [None])
        if role != "B":
            continue
        for i, j, a, b in spans(text, offsets):
            value = text[a:b]
            assert value == raw[loc[a] : loc[b - 1] + 1]
            positions.append((start + i, start + j, value, (k, a, b)))

    windows, limits = [], []
    begin = 0
    while True:
        end = min(len(body), begin + 510 - len(prefix))
        lead = prefix + ([roles[begin]] if begin and roles[begin] is not None else [])
        window = lead + body[begin:end]
        if window[-1] != sep:
            window.append(sep)
        assert len(window) <= 512
        limits.append((begin, end, len(lead) - begin))
        windows.append(window)
        if end >= len(body):
            break
        begin += 320

    group = {NONE: 0}
    origins = [None]
    packed = []
    for i, j, s, origin in positions:
        owner = 0
        if len(limits) > 1:
            owner = max(
                range(len(limits)), key=lambda w: min(i - limits[w][0], limits[w][1] - 1 - j)
            )
        a, b, off = limits[owner]
        assert a <= i <= j < b
        if s not in group:
            group[s] = len(group)
            if keep:
                origins.append(origin)
        packed.append((owner, i + off, j + off, group[s]))
    target = group.get(row["target"], -1)
    return Example(
        windows,
        np.asarray(packed, dtype=np.int32).reshape(-1, 4),
        target,
        list(group) if keep else [],
        origins,
        len(group),
    )


def dataset(split):
    tok = Tokenizer.from_file(str(MODELS / "modern/tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    stats = Counter()
    samples = []
    for row in rows(split):
        ex = build(tok, row, split != "full")
        samples.append(ex)
        stats["dialogs"] += 1
        stats["windows"] += len(ex.windows)
        stats["spans"] += len(ex.spans)
        if row["target"] is not None:
            stats["positive"] += row["target"] != NONE
            stats["covered"] += ex.target > 0
            stats[row["split"] + "_covered"] += ex.target > 0
    print("features", split, dict(stats), flush=True)
    if split == "full":
        assert (
            stats["dialogs"],
            stats["positive"],
            stats["train_covered"],
            stats["val_covered"],
        ) == (23497, 8042, 6755, 1257)
    return samples, dict(stats)
