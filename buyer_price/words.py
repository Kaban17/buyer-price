"""Суммы словами. В кандидаты попадает не каждое числительное.

Малое число входит только перед множителем: "пять тысяч", "полтора ляма".
Отдельно стоят сотни и выше и четыре сленговых слова: "сотку", "полтинник",
"косарь", "лям". "два", "пять штук", "два часа", "десятку" и "пятерку" не входят.
"""

from __future__ import annotations

import re

from buyer_price.spans import Span

_TOKEN = re.compile(r"[А-Яа-яЁё]+")
_DIGIT = re.compile(r"\d")

_UNITS = {
    "один": 1,
    "одна": 1,
    "одну": 1,
    "одной": 1,
    "одним": 1,
    "два": 2,
    "две": 2,
    "двух": 2,
    "три": 3,
    "трех": 3,
    "четыре": 4,
    "четырех": 4,
    "пять": 5,
    "пяти": 5,
    "шесть": 6,
    "шести": 6,
    "семь": 7,
    "семи": 7,
    "восемь": 8,
    "восьми": 8,
    "девять": 9,
    "девяти": 9,
}
_TEENS = {
    "десять": 10,
    "одиннадцать": 11,
    "двенадцать": 12,
    "тринадцать": 13,
    "четырнадцать": 14,
    "пятнадцать": 15,
    "шестнадцать": 16,
    "семнадцать": 17,
    "восемнадцать": 18,
    "девятнадцать": 19,
    "десяти": 10,
    "одиннадцати": 11,
    "двенадцати": 12,
    "тринадцати": 13,
    "четырнадцати": 14,
    "пятнадцати": 15,
    "шестнадцати": 16,
    "семнадцати": 17,
    "восемнадцати": 18,
    "девятнадцати": 19,
}
_TENS = {
    "двадцать": 20,
    "тридцать": 30,
    "сорок": 40,
    "пятьдесят": 50,
    "шестьдесят": 60,
    "семьдесят": 70,
    "восемьдесят": 80,
    "девяносто": 90,
    "двадцати": 20,
    "тридцати": 30,
    "сорока": 40,
    "пятидесяти": 50,
    "шестидесяти": 60,
    "семидесяти": 70,
    "восьмидесяти": 80,
    "девяноста": 90,
}
_HUNDREDS = {
    "сто": 100,
    "двести": 200,
    "триста": 300,
    "четыреста": 400,
    "пятьсот": 500,
    "шестьсот": 600,
    "семьсот": 700,
    "восемьсот": 800,
    "девятьсот": 900,
    "ста": 100,
    "двухсот": 200,
    "трехсот": 300,
    "четырехсот": 400,
    "пятисот": 500,
    "шестисот": 600,
    "семисот": 700,
    "восьмисот": 800,
    "девятисот": 900,
}
_HALF = {"полтора": 1.5, "полторы": 1.5}
_SCALE = {
    "тысяча": 1_000,
    "тысячи": 1_000,
    "тысяч": 1_000,
    "тысячу": 1_000,
    "тысяче": 1_000,
    "тыс": 1_000,
    "миллион": 1_000_000,
    "миллиона": 1_000_000,
    "миллионов": 1_000_000,
    "миллиону": 1_000_000,
    "млн": 1_000_000,
    "лям": 1_000_000,
    "ляма": 1_000_000,
    "лямов": 1_000_000,
    "косарь": 1_000,
    "косаря": 1_000,
    "косарей": 1_000,
}
# Отдельные слова. "десятку", "пятерку", "семерку", "шестерку" сюда не входят.
_SLANG = {
    "сотка": 100,
    "сотку": 100,
    "полтинник": 50,
    "полтинника": 50,
    "косарь": 1_000,
    "косаря": 1_000,
    "косарей": 1_000,
    "лям": 1_000_000,
    "ляма": 1_000_000,
    "лямов": 1_000_000,
}
_CURRENCY = {"руб": 1, "рубля": 1, "рублей": 1, "р": 1}


def word_spans(text: str, message_index: int = 0) -> list[Span]:
    spans: list[Span] = []
    base = 0
    for line in text.split("\n"):
        spans.extend(_line_spans(line, base, message_index))
        base += len(line) + 1
    return spans


def word_value(text: str) -> float | None:
    """Число для сравнения. None, если строка не чистая словесная сумма."""
    if _DIGIT.search(text):
        return None
    tokens = _tokens(text)
    parsed = _parse([token for token, _start, _end in tokens])
    if parsed is None:
        return None
    count, value = parsed
    if count != len(tokens):
        return None
    return value


def word_has_unit(text: str) -> bool:
    norms = [token for token, _start, _end in _tokens(text)]
    return any(token in _SCALE or token in _SLANG or token in _CURRENCY for token in norms)


def _line_spans(line: str, base: int, message_index: int) -> list[Span]:
    tokens = _tokens(line)
    spans: list[Span] = []
    index = 0
    while index < len(tokens):
        parsed = _parse([token for token, _start, _end in tokens[index:]])
        if parsed is None:
            index += 1
            continue
        count, _value = parsed
        start = tokens[index][1]
        end = tokens[index + count - 1][2]
        spans.append(Span(text=line[start:end], start=base + start, end=base + end, message_index=message_index))
        index += count
    return spans


def _tokens(text: str) -> list[tuple[str, int, int]]:
    found = []
    for match in _TOKEN.finditer(text):
        norm = match.group().casefold().replace("ё", "е")
        found.append((norm, match.start(), match.end()))
    return found


def _parse(tokens: list[str]) -> tuple[int, float] | None:
    if not tokens:
        return None
    total = 0.0
    index = 0
    used = 0
    saw_scale = False
    started_hundreds = False
    saw_group = False
    while index < len(tokens):
        group, length, hundreds = _group(tokens[index:])
        if length == 0:
            break
        if not saw_group and hundreds:
            started_hundreds = True
        saw_group = True
        nxt = index + length
        if nxt < len(tokens) and tokens[nxt] in _SCALE:
            total += group * _SCALE[tokens[nxt]]
            index = nxt + 1
            used = index
            saw_scale = True
            continue
        total += group
        index = nxt
        used = index
        break
    if not saw_group:
        if tokens[0] not in _SLANG:
            return None
        total = float(_SLANG[tokens[0]])
        used = 1
    elif not (saw_scale or (started_hundreds and total >= 100)):
        return None
    if total <= 0 or used == 0:
        return None
    if used < len(tokens) and tokens[used] in _CURRENCY:
        used += 1
    return used, float(total)


def _group(tokens: list[str]) -> tuple[float, int, bool]:
    if not tokens:
        return 0.0, 0, False
    if tokens[0] in _HALF:
        return _HALF[tokens[0]], 1, False
    index = 0
    total = 0.0
    hundreds = tokens[0] in _HUNDREDS
    if hundreds:
        total += _HUNDREDS[tokens[0]]
        index = 1
    if index < len(tokens) and tokens[index] in _TENS:
        total += _TENS[tokens[index]]
        index += 1
    elif index < len(tokens) and tokens[index] in _TEENS:
        total += _TEENS[tokens[index]]
        index += 1
    elif index < len(tokens) and tokens[index] in _UNITS:
        total += _UNITS[tokens[index]]
        index += 1
    if index == 0:
        return 0.0, 0, False
    return total, index, hundreds
