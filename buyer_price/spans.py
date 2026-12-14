"""Фрагменты цены в репликах покупателя.

Кандидат — кусок исходного текста: число и прилипшая к нему единица
либо фраза из словаря. Слова «за», «до», «максимум», «бюджет», «около»
в фрагмент не входят.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from buyer_price.load import Chat

# Словесные суммы из train плюс формы из плана. Совпадение без учёта регистра,
# в ответ возвращается исходный кусок текста.
_WORD_PRICES = (
    "один миллион восемьсот руб",
    "семьсот пятьдесят доллар",
    "пятьдесят тысяч рублей",
    "девятнадцать тысяч",
    "одну тысячу рублей",
    "полмиллиона рублей",
    "двести шестьдесят",
    "миллион пятьдесят",
    "двести пятьдесят",
    "миллион тридцать",
    "четыре четыреста",
    "миллион пятьсят",
    "миллион двести",
    "пятьсот тысяч",
    "тысячу рублей",
    "четыре триста",
    "два миллиона",
    "один миллион",
    "сорок восемь",
    "двестиписят",
    "тысячи две",
    "четыре млн",
    "полтинник",
    "пятьдесят",
    "единичку",
    "пол цены",
    "десятку",
    "лям чик",
    "полтора",
    "пятёрку",
    "трёхсот",
    "милион",
    "мильон",
    "пару т",
    "миллион",
    "тысяча",
    "тысячу",
    "лимон",
    "лямон",
    "сотку",
    "шесть",
    "пять",
    "тыщу",
    "две",
    "лям",
    "три",
    "тыс",
)

_SEP = r"[ \u00a0\u202f]"
_APO = r"['’ʼ`]"
_NUM = (
    rf"(?:\d{{1,3}}(?:{_SEP}\d{{3}})+"
    rf"|\d{{1,3}}(?:\.\d{{3}})+"
    rf"|\d{{1,3}}(?:{_APO}\d{{3}})+"
    rf"|\d+[.,]\d+"
    rf"|\d+)"
)
_UNIT = (
    r"(?:"
    r"тысяч(?:и|а|у|ей)?"
    r"|тыщ(?:и|а|у)?"
    r"|тыс\.?"
    r"|т\.\s*р\.?"
    r"|тр"
    r"|рублей"
    r"|рубля"
    r"|руб\.?(?:/мес)?"
    r"|млн\.?"
    r"|миллион(?:а|ов)?"
    r"|мил"
    r"|млр\.?"
    r"|мл"
    r"|мр"
    r"|лям(?:а|он|чик)?"
    r"|₽"
    r"|\$"
    r"|[кКkK]"
    r"|[тТ]"
    r"|[рР]\.?"
    r"|[мМ]"
    r")(?!\w)"
)
# Второй кусок закрывает «1 млн 50», «4млн 900 т» и «5300 000».
_CHUNK = rf"{_NUM}(?:\s*\.?\s*{_UNIT}){{0,3}}"
_ONE = rf"{_CHUNK}(?:\s+{_CHUNK}){{0,2}}"
_PRICE = re.compile(rf"(?<!\d){_ONE}(?:\s*[-–—]\s*{_ONE})?", re.IGNORECASE)
_WORDS = re.compile(
    r"(?<!\w)(?:"
    + "|".join(re.escape(phrase) for phrase in sorted(_WORD_PRICES, key=len, reverse=True))
    + r")(?!\w)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Span:
    text: str
    start: int
    end: int
    message_index: int


def find_spans(text: str, message_index: int = 0) -> list[Span]:
    found: list[Span] = []
    for match in _PRICE.finditer(text):
        found.append(_span(text, match.start(), match.end(), message_index))
    for match in _WORDS.finditer(text):
        found.append(_span(text, match.start(), match.end(), message_index))
    return _resolve(found)


def buyer_spans(chat: Chat) -> list[Span]:
    spans: list[Span] = []
    for index, message in enumerate(chat.messages):
        if message.side:
            continue
        spans.extend(find_spans(message.text, message_index=index))
    return spans


def covers(spans: list[Span], target: str) -> bool:
    return any(target in span.text for span in spans)


def _span(text: str, start: int, end: int, message_index: int) -> Span:
    return Span(text=text[start:end], start=start, end=end, message_index=message_index)


def _resolve(spans: list[Span]) -> list[Span]:
    ordered = sorted(spans, key=lambda span: (span.message_index, span.start, -(span.end - span.start)))
    kept: list[Span] = []
    last_index = None
    last_end = -1
    for span in ordered:
        if span.message_index == last_index and span.start < last_end:
            continue
        kept.append(span)
        last_index = span.message_index
        last_end = span.end
    return kept
