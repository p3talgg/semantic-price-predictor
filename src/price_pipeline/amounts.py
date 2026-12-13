"""Candidate grammars evaluated in R003. Every span is local to one original turn."""

import re

TECH = re.compile(r"<[^<>]{1,100}>|\\u[0-9a-fA-F]{4}")
NUM = re.compile(r"(?<!\d)(?:\d{1,3}(?:[ \u00a0]\d{3})+|\d+)(?:[.,]\d+)?")
UNIT = re.compile(
    r"[ \u00a0]*(?:миллион(?:ов|а)?|млн|тысяч(?:и|у|а)?|тыс|т\.?[ \u00a0]?р|[ктk]|рублей|рубля|рубль|руб|р)(?![а-яёa-z])|[ \u00a0]*[₽€$]",
    re.I,
)


def clear(t, a, b):
    return not ((a > 0 and t[a - 1].isdecimal()) or (b < len(t) and t[b].isdecimal()))


def mentions(t):
    """Спаны [start,end) в оригинале, без склейки через маску."""
    ends = {}
    for a, b in free_parts(t):
        for m in NUM.finditer(t[a:b]):
            i, j = a + m.start(), a + m.end()
            ends[i, j] = "core"
            unit = UNIT.match(t, j, b)
            if unit:
                k = unit.end()
                ends[i, k] = "unit"
                if k < b and t[k] == ".":
                    ends[i, k + 1] = "period"
    return [(i, j, t[i:j], kind) for (i, j), kind in sorted(ends.items())]


def free_parts(t):
    a = 0
    for m in TECH.finditer(t):
        yield a, m.start()
        a = m.end()
    yield a, len(t)


WORD = re.compile(
    r"(?<!\w)(?:ноль|од(?:ин|на|ну|но)|дв[ае]|три|четыре|пять|шесть|семь|восемь|девять|десять|"
    r"одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|"
    r"восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|"
    r"восемьдесят|девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|"
    r"восемьсот|девятьсот|тысяч(?:а|и|у)?|миллион(?:а|ов)?|полтор[аы]|полтинник|"
    r"сот(?:ка|ку|ня|ни|ен)|косар(?:ь|я|ей)|лям(?:а|ов)?)(?!\w)",
    re.I,
)
NUMBER = r"\d+(?:[ \u00a0]\d{3}(?!\d))*(?:[.,]\d+)*"
SCALE = r"миллиард(?:а|ов)?|млрд|миллион(?:а|ов)?|млн|лям(?:а|ов)?|тысяч(?:и|у|а)?|тыс|косар(?:ь|я|ей)|[кkт]"
CUR = r"руб(?:лей|ля|ль)?|р|₽|доллар(?:а|ов)?|евро|[$€]"
AMOUNT = re.compile(
    r"(?<!\d)(?P<num>" + NUMBER + r")"
    r"(?:[ \u00a0]*(?P<scale>" + SCALE + r")(?![а-яёa-z])\.?)?"
    r"(?:[ \u00a0]*(?P<cur>" + CUR + r")(?![а-яёa-z])\.?)?",
    re.I,
)
RANGE = re.compile(
    r"(?<!\d)("
    + NUMBER
    + r")[ \u00a0]*(?:[-–—]|до)[ \u00a0]*("
    + NUMBER
    + r")(?:[ \u00a0]*(?:"
    + SCALE
    + "|"
    + CUR
    + r")(?!\w)\.?)?",
    re.I,
)


def spans_in(text):
    """Independent candidate layers. All coordinates address the original message."""
    layers = {k: set() for k in ("digit", "amount", "word", "range")}
    vals = []
    for a, b in free_parts(text):
        piece = text[a:b]
        for d in re.finditer(r"\d+", piece):
            layers["digit"].add((a + d.start(), a + d.end()))
        for m in AMOUNT.finditer(piece):
            left, end = a + m.start(), a + m.end()
            layers["amount"].update([(left, end), (left, a + m.end("num"))])
            if m["scale"]:
                layers["amount"].add((left, a + m.end("scale")))
            if text[end - 1] == ".":
                layers["amount"].add((left, end - 1))
            vals.append((left, end, m["num"], m["scale"] or "", m["cur"] or ""))
        words = list(WORD.finditer(piece))
        for i, w in enumerate(words):
            for j in range(i, min(i + 6, len(words))):
                if j > i and piece[words[j - 1].end() : words[j].start()] not in (" ", "\xa0"):
                    break
                end = words[j].end()
                layers["word"].add((a + w.start(), a + end))
                unit = re.match(r"[ \u00a0]+(?:" + CUR + r")(?!\w)\.?", piece[end:], re.I)
                if unit:
                    layers["word"].add((a + w.start(), a + end + unit.end()))
        for m in RANGE.finditer(piece):
            layers["range"].update([(a + m.start(), a + m.end()), (a + m.start(2), a + m.end())])
    return layers, vals
