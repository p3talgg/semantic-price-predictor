"""Independent generative and multiple-choice tasks. No encoder answers in training."""

import json
from collections import Counter

from tokenizers import Tokenizer

from src.common import MODELS, NONE, RUN, locate, numeric, rows, spans_in

LETTERS = "ABCDEFGHIJKL"
SPEAKERS = {"A": "П", "B": "Б"}
INSTRUCTION = "Б покупает, П продаёт. Максимальная действующая ставка Б за товар"
PROMPTS = {
    "qwen": INSTRUCTION + " или бюджет. Дословно из Б или NONE. Без доставки, скидки и доплаты.",
    "judge": INSTRUCTION + " или бюджет. Выбери букву. N нет ставки, Z нет точного варианта.",
}


def candidates(row, proposals=()):
    turns = row["turns"]
    options = numeric(turns)
    for i, (role, s, _, _) in enumerate(turns):
        if role != "B":
            continue
        layers, _ = spans_in(s)
        for a, b in sorted(layers["word"] | layers["range"]):
            if s[a:b].strip() == s[a:b] and len(s[a:b]) <= 48:
                options.setdefault(s[a:b], (i, a, b))
    priority = set()
    for word in proposals:
        where = locate(turns, word)
        if where is not None:
            priority.add(word)
            options.setdefault(word, where)

    def key(word):
        i, a, b = options[word]
        return i, a, -b

    ordered = sorted(options, key=key)
    if len(ordered) > len(LETTERS):
        ranked = sorted(ordered, key=lambda w: (w in priority, key(w)), reverse=True)
        ordered = sorted(ranked[: len(LETTERS)], key=key)
    return ordered


def load_votes(split):
    result = []
    for name in ["reader", "qwen"]:
        with (RUN / f"{name}_{split}.jsonl").open(encoding="utf-8") as stream:
            result.append([json.loads(line) for line in stream])
    return list(zip(*result, strict=True))


class Dialogs:
    def __init__(self, name, limit=512):
        self.name = name
        self.tokenizer = Tokenizer.from_file(str(MODELS / name / "tokenizer.json"))
        self.limit = limit
        self.codes = {ch: self.single(ch) for ch in LETTERS + "NZ"}
        self.eos = self.single("<|im_end|>")
        self.pad = self.single("<|endoftext|>")
        self.none = self.single(NONE)
        self.prefix = self.encode("<|im_start|>user\n" + PROMPTS[name] + "\n")
        self.suffix = self.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")

    def encode(self, s):
        return self.tokenizer.encode(s, add_special_tokens=False).ids

    def single(self, s):
        (idx,) = self.encode(s)
        return idx

    def prompt(self, row, options):
        body = (
            row["vertical"]
            + "\n"
            + "\n".join(
                SPEAKERS[role] + ":" + s.replace("<|", "< |") for role, s, _, _ in row["turns"]
            )
        )
        context = self.encode(body)
        extra = []
        if self.name == "judge":
            extra = self.encode("\n" + " ".join(ch + "=" + v for ch, v in zip(LETTERS, options)))
        available = self.limit - len(self.prefix) - len(self.suffix) - len(extra)
        if available < 32:
            raise ValueError("options overflow")
        truncated = len(context) > available
        if truncated:
            gap = self.encode("\n...\n")
            head = available // 3
            context = context[:head] + gap + context[-(available - head - len(gap)) :]
        return self.prefix + context + extra + self.suffix, truncated

    def prepare(self, split):
        training = split == "full"
        votes = load_votes(split) if self.name == "judge" and not training else None
        items = []
        stats = Counter()
        for r in rows(split):
            proposals = []
            if votes is not None:
                reader, writer = votes[r["line"] - 1]
                assert all(
                    x["chat_id"] == r["chat_id"] and x["line"] == r["line"]
                    for x in (reader, writer)
                )
                if reader["answer"] == writer["answer"]:
                    stats["agreement"] += 1
                    continue
                proposals = [reader["answer"], writer["answer"]]
            choices = candidates(r, proposals) if self.name == "judge" else []
            prompt, truncated = self.prompt(r, choices)
            stats["truncated"] += truncated
            stats["tokens"] += len(prompt)
            stats["dialogs"] += 1
            target = []
            if training:
                gold = r["target"]
                if self.name == "judge":
                    label = (
                        "N"
                        if gold == NONE
                        else LETTERS[choices.index(gold)]
                        if gold in choices
                        else "Z"
                    )
                    stats["label_" + label] += 1
                    target = [self.codes[label]]
                else:
                    target = self.encode(gold) + [self.eos]
                    stats["max_answer"] = max(stats["max_answer"], len(target))
            items.append((prompt, target, None if training else r, choices))
        if training:
            assert len(items) == 23497
        if votes is not None:
            assert stats["agreement"] + len(items) == len(votes)
        return items, dict(stats)

    def prepared_training(self):
        """One-use CPU prefetch, invalidated by any input or preprocessing change."""
        path = self.cache_file()
        if path.exists():
            data = json.loads(path.read_text(encoding="utf8"))
            path.unlink()
            if len(data["items"]) != 23497:
                raise ValueError("Invalid training cache")
            print("Loaded prefetched training inputs", self.name, flush=True)
            return data["items"], data["stats"]
        return self.prepare("full")

    def cache_file(self):
        import hashlib
        from pathlib import Path

        from src.common import DATA

        root = Path(__file__).resolve().parent
        digest = hashlib.sha256()
        for path in [
            DATA / "train.csv",
            DATA / "val.csv",
            MODELS / self.name / "tokenizer.json",
            root / "dialogs.py",
            root / "common.py",
            root / "price_pipeline/text.py",
            root / "price_pipeline/amounts.py",
        ]:
            digest.update(path.read_bytes())
        return RUN / f"{self.name}-{self.limit}-{digest.hexdigest()}.prefetch"


if __name__ == "__main__":
    import sys

    d = Dialogs(sys.argv[1], 896)
    dest = d.cache_file()
    items, stats = d.prepare("full")
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(dict(items=items, stats=stats), ensure_ascii=False, separators=(",", ":")),
        encoding="utf8",
    )
    tmp.replace(dest)
    print(d.name, stats, flush=True)
