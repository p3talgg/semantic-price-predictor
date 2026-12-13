"""Merge the three predictions, validate exact quotes and publish one local CSV."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from math import isfinite

from src.common import NONE, RUN, dump, identity, locate, rows, save_predictions
from src.dialogs import load_votes


def choose(reader, writer, judge):
    """Weights fixed before inference. A missing quote has no vote."""
    a, b = reader["answer"], writer["answer"]
    if a == b:
        return a, "agreement", None
    if judge["answer"] == "OFF_LIST":
        return a, "off_list_reader", None
    models = [(0.4, reader), (0.3, judge)]
    if b is not None:
        models.append((0.3, writer))
    score = sum(w * (1 - m["p_none"]) for w, m in models) / sum(w for w, _ in models)
    if not isfinite(score) or not 0 <= score <= 1:
        raise ValueError("invalid presence score")
    if score <= 0.5:
        return NONE, "no_bid", score
    if b and b != NONE and judge["answer"] == b:
        return b, "confirmed_quote", score
    if a != NONE:
        return a, "reader_quote", score
    return NONE, "unconfirmed_quote", score


def verify(path, source):
    with path.open(encoding="utf-8", newline="") as stream:
        table = csv.reader(stream, strict=True)
        if next(table) != ["chat_id", "target_price"]:
            raise ValueError("incorrect header")
        seen = set()
        for row, (key, value) in zip(source, table, strict=True):
            if key != row["chat_id"] or not key or key in seen:
                raise ValueError(f"invalid ID on line {row['line']}")
            if value != NONE and locate(row["turns"], value) is None:
                raise ValueError(f"invalid buyer quote on line {row['line']}")
            seen.add(key)
    return len(seen)


def main():
    source = list(rows("test"))
    if len(source) != 3349:
        raise ValueError("expected the official 3349 test rows")
    votes = load_votes("test")
    judges = {}
    with (RUN / "judge_test.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            j = json.loads(line)
            if j["line"] in judges:
                raise ValueError("duplicate judge record")
            judges[j["line"]] = j
    reasons = Counter()
    stats = defaultdict(Counter)
    trace = []
    for row, (a, b) in zip(source, votes, strict=True):
        j = judges.pop(row["line"], None)
        if (j is None) != (a["answer"] == b["answer"]):
            raise ValueError("judge coverage mismatch")
        for m in (a, b, j):
            if m is None:
                continue
            if identity(m) != identity(row):
                raise ValueError("misaligned model predictions")
            if (
                m["answer"] not in (None, NONE, "OFF_LIST")
                and locate(row["turns"], m["answer"]) is None
            ):
                raise ValueError("nonliteral quote")
        answer, reason, score = choose(a, b, j)
        at = locate(row["turns"], answer)
        if answer != NONE and at is None:
            raise ValueError("unable to verify the quote")
        reasons[reason] += 1
        group = stats[row["vertical"]]
        group.update(
            rows=1,
            prices=int(answer != NONE),
            judged=int(j is not None),
            invalid_generation=int(b["answer"] is None),
            changed_reader=int(answer != a["answer"]),
        )
        trace.append(dict(**identity(row), answer=answer, at=at, reason=reason, presence=score))
    if judges:
        raise ValueError("extra judge records")
    tmp = RUN / "answer.csv.tmp"
    with tmp.open("w", encoding="utf8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["chat_id", "target_price"])
        out.writerows((r["chat_id"], r["answer"]) for r in trace)
    count = verify(tmp, source)
    summary = dict(
        rows=count,
        sha256=hashlib.sha256(tmp.read_bytes()).hexdigest(),
        reasons=reasons,
        verticals=stats,
    )
    save_predictions("trace", trace)
    dump(RUN / "summary.json", summary)
    tmp.replace(RUN / "answer.csv")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
