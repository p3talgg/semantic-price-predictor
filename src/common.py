"""Shared CSV reader. Keep IDs as strings and offsets relative to a single message."""

import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

from src.price_pipeline.amounts import TECH, clear, mentions, spans_in
from src.price_pipeline.text import project

NONE = "NONE"
DATA = Path(os.environ.get("DATA", "data"))
MODELS = Path(os.environ.get("MODELS", "artifacts/base"))
RUN = Path(os.environ.get("RUN", "artifacts"))
RUN.mkdir(exist_ok=True, parents=True)


def init(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True


def rows(split):
    parts = ["train", "val"] if split == "full" else [split]
    for part in parts:
        with (DATA / (part + ".csv")).open(encoding="utf-8-sig", newline="") as f:
            for i, row in enumerate(csv.DictReader(f), 1):
                turns = []
                for m in json.loads(row["payload"]):
                    assert type(m["side"]) is bool
                    s, loc = project(m["text"], "canon")
                    turns.append(("A" if m["side"] else "B", s, m["text"], loc))
                yield dict(
                    split=part,
                    line=i,
                    chat_id=row["chat_id"],
                    vertical=row["vertical"],
                    turns=turns,
                    target=row.get("target"),
                )


def numeric(turns):
    result = {}
    for k, (role, text, raw, loc) in enumerate(turns):
        if role != "B":
            continue
        layers, _ = spans_in(text)
        pairs = (
            set(layers["digit"]) | set(layers["amount"]) | {(a, b) for a, b, *_ in mentions(text)}
        )
        for a, b in sorted(pairs):
            if loc[a] is not None and loc[b - 1] is not None and clear(raw, loc[a], loc[b - 1] + 1):
                assert raw[loc[a] : loc[b - 1] + 1] == text[a:b]
                result.setdefault(text[a:b], (k, a, b))
    return result


def locate(turns, answer):
    if not answer or answer == NONE or answer.strip() != answer:
        return None
    for k, (role, text, raw, loc) in enumerate(turns):
        if role != "B":
            continue
        a = text.find(answer)
        while a >= 0:
            b = a + len(answer)
            if (
                not any(m.start() < b and m.end() > a for m in TECH.finditer(text))
                and raw[loc[a] : loc[b - 1] + 1] == answer
            ):
                return (k, a, b)
            a = text.find(answer, a + 1)
    return None


def dump(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def save_predictions(name, records, partial=False):
    records = sorted(records, key=lambda r: r["line"])
    assert len({r["line"] for r in records}) == len(records)
    if not partial:
        assert all(i == r["line"] for i, r in enumerate(records, 1))
    output = RUN / (name + ".jsonl")
    tmp = output.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(output)


def identity(row):
    return {k: row[k] for k in ("line", "chat_id", "vertical")}


def batches(lengths, max_items, budget, shuffle):
    # Nearly identical lengths in a batch. Shuffle batches rather than dropping tails.
    order = list(range(len(lengths)))
    if shuffle:
        random.shuffle(order)
    order.sort(key=lambda i: lengths[i][0])
    batches, group, windows = [], [], 0
    for i in order:
        width, count = lengths[i]
        if group and (len(group) >= max_items or width * (windows + count) > budget):
            batches.append(group)
            group, windows = [], 0
        group.append(i)
        windows += count
    if group:
        batches.append(group)
    if shuffle:
        random.shuffle(batches)
    return batches
