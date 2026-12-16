"""Фрагменты цены в репликах покупателя.

Кандидат — кусок исходного текста: число и прилипшая к нему единица.
Слова "за", "до", "максимум", "бюджет", "около" в фрагмент не входят.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from buyer_price.load import Chat

_SEP = r"[ \u00a0\u202f]"
_APO = r"['’ʼ`]"
_NUM = (
    rf"(?:\d{{1,3}}(?:{_SEP}\d{{3}})+"
    rf"|\d{{1,3}}(?:\.\d{{3}})+"
    rf"|\d{{1,3}}(?:{_APO}\d{{3}})+"
    rf"|\d+[.,]\d+"
    rf"|\d+)"
)
# У сокращения точка входит в фрагмент, даже если дальше сразу буква.
# У полного слова ("тысяч.") точка - конец предложения и в цену не входит.
_UNIT_WORD = (
    r"(?:"
    r"тысяч(?:и|а|у|ей)?"
    r"|рублей"
    r"|рубля"
    r"|миллион(?:а|ов)?"
    r"|лям(?:а|он|чик)?"
    r"|₽"
    r"|\$"
    r")(?!\w)"
)
_UNIT_DOT = (
    r"(?:"
    r"тыщ(?:и|а|у)?"
    r"|тыс"
    r"|т\.\s*р"
    r"|тр"
    r"|руб(?:/мес)?"
    r"|млн"
    r"|мил"
    r"|млр"
    r"|мл"
    r"|мр"
    r"|[кКkK]"
    r"|[тТ]"
    r"|[рР]"
    r"|[мМ]"
    r")(?:\.|(?!\w))"
)
_UNIT = rf"(?:{_UNIT_WORD}|{_UNIT_DOT})"
# Пробел, не перевод строки: иначе "10 млн" склеивается с "6" на следующей строке.
_GAP = r"[ \u00a0\u202f]*"
_CHUNK = rf"{_NUM}(?:{_GAP}\.?{_GAP}{_UNIT}){{0,3}}"
_ONE = rf"{_CHUNK}(?:[ \u00a0\u202f]+{_CHUNK}){{0,2}}"
_PRICE = re.compile(rf"(?<!\d){_ONE}(?:\s*[-–—]\s*{_ONE})?", re.IGNORECASE)


@dataclass(frozen=True)
class Span:
    text: str
    start: int
    end: int
    message_index: int


def merge_spans(*groups: list[Span]) -> list[Span]:
    found: list[Span] = []
    for group in groups:
        found.extend(group)
    return _resolve(found)


def find_spans(text: str, message_index: int = 0) -> list[Span]:
    found: list[Span] = []
    for match in _PRICE.finditer(text):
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
