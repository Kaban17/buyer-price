"""Выбор максимальной цены покупателя.

Число нужно только для сравнения. В ответ уходит исходный текст фрагмента.
Диапазон заменяется его верхней границей в том виде, как она написана.
"""

from __future__ import annotations

import re

from buyer_price.load import Chat
from buyer_price.metric import NONE
from buyer_price.spans import Span, find_spans

_NUM = re.compile(
    r"\d{1,3}(?:[ \u00a0\u202f]\d{3})+"
    r"|\d{1,3}(?:\.\d{3})+"
    r"|\d{1,3}(?:['’ʼ`]\d{3})+"
    r"|\d+[.,]\d+"
    r"|\d+"
)
_RANGE = re.compile(r"^(?P<left>.+?)\s*[-–—]\s*(?P<right>.+)$")
_MILLION = re.compile(
    r"миллион|млн|мил|млр|(?<=\d)\s*мл\.?|(?<=\d)\s*мр\.?|лям|(?<=\d)\s*м\.?",
    re.IGNORECASE,
)
_THOUSAND = re.compile(
    r"тысяч|тыс|тыщ|т\.\s*р|(?<=\d)\s*тр|(?<=\d)\s*[ктk]\.?|(?<=\d)\s*т\.?",
    re.IGNORECASE,
)
_REJECT = re.compile(
    r"скидк|доставк|залог|рассроч|процент|ставк|пробег|(?<!\w)км(?!\w)|метр|м²|кв\.?\s*м|артикул|(?<!\w)год[ау]?(?!\w)|л\.\s*с|%|(?<!\w)лет(?!\w)|(?<!\w)кг(?!\w)|(?<!\w)шт\.?(?!\w)|(?<!\w)час",
    re.IGNORECASE,
)
_OFFER_AFTER = re.compile(
    r"^\s*(?:отдадите|отдам|заберу|возьму|можно|устроит|ид[её]т|пойд[её]т|норм)",
    re.IGNORECASE,
)
_OFFER = re.compile(
    r"(?:^|[\s,.(])(?:за|до|максимум|бюджет\w*|готов\w*|могу|хочу|беру|заберу|возьму|отдам|отдадите|предложу|наличн\w*)(?!\w)",
    re.IGNORECASE,
)
_FILLER = re.compile(
    r"\b(за|до|максимум|бюджет\w*|готов\w*|могу|хочу|беру|заберу|возьму|отдам|отдадите|предложу|привет\w*|здравствуйте|добрый|день|утро|вечер|можно)\b",
    re.IGNORECASE,
)


def choose_max(chat: Chat) -> str:
    """Самый ранний способ: максимальный фрагмент покупателя, без отсева."""
    return _pick(chat, reject_bare=False, reject_context=False)


def choose_context(chat: Chat) -> str:
    """Второй способ: убрать доставку, год, метры и цену, которую назвал только продавец."""
    return _pick(chat, reject_bare=False, reject_context=True)


def choose(chat: Chat) -> str:
    """Текущий способ: оставить сумму с единицей или со своим предложением покупателя."""
    return _pick(chat, reject_bare=True, reject_context=True)


APPROACHES = (
    ("все фрагменты", choose_max),
    ("без чужих сумм", choose_context),
    ("только своя цена", choose),
)


def _pick(chat: Chat, *, reject_bare: bool, reject_context: bool) -> str:
    seller_values = _seller_values(chat) if reject_context else set()
    offers: list[tuple[float, int, int, str]] = []
    for index, message in enumerate(chat.messages):
        if message.side:
            continue
        for span in find_spans(message.text, message_index=index):
            if _rejected(message.text, span, seller_values, reject_bare, reject_context):
                continue
            surface, value = offer(span.text)
            if value is None:
                continue
            offers.append((value, index, span.start, surface))
    if not offers:
        return NONE
    return max(offers)[3]


def offer(text: str) -> tuple[str, float | None]:
    match = _RANGE.match(text)
    if match and _NUM.search(match.group("left")) and _NUM.search(match.group("right")):
        right = match.group("right")
        return right, to_number(right)
    return text, to_number(text)


def to_number(text: str) -> float | None:
    numbers = [_token_value(token) for token in _NUM.findall(text)]
    if not numbers:
        return None
    if _MILLION.search(text) and len(numbers) >= 2:
        extra = numbers[1] * 1000 if numbers[1] < 1000 else numbers[1]
        return numbers[0] * 1_000_000 + extra
    if _MILLION.search(text):
        return numbers[0] * 1_000_000
    if _THOUSAND.search(text):
        return numbers[0] * 1000
    if (
        len(numbers) >= 2
        and numbers[0] >= 1000
        and numbers[1] == int(numbers[1])
        and len(str(int(numbers[1]))) == 3
    ):
        return float(f"{int(numbers[0])}{int(numbers[1]):03d}")
    return numbers[0]


def _token_value(token: str) -> float:
    if re.fullmatch(r"\d{1,3}(?:[ \u00a0\u202f]\d{3})+", token):
        return float(re.sub(r"[ \u00a0\u202f]", "", token))
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", token):
        return float(token.replace(".", ""))
    if re.fullmatch(r"\d{1,3}(?:['’ʼ`]\d{3})+", token):
        return float(re.sub(r"['’ʼ`]", "", token))
    if re.fullmatch(r"\d+,\d{3}", token):
        return float(token.replace(",", ""))
    if re.fullmatch(r"\d+[.,]\d+", token):
        return float(token.replace(",", "."))
    return float(token)


def _seller_values(chat: Chat) -> set[int]:
    values: set[int] = set()
    for index, message in enumerate(chat.messages):
        if not message.side:
            continue
        for span in find_spans(message.text, message_index=index):
            value = to_number(span.text)
            if value is not None:
                values.add(round(value))
    return values


def _rejected(
    text: str,
    span: Span,
    seller_values: set[int],
    reject_bare: bool,
    reject_context: bool,
) -> bool:
    if not reject_context and not reject_bare:
        return False
    before = text[max(0, span.start - 24) : span.start]
    after = text[span.end : span.end + 16]
    if reject_context and _REJECT.search(before[-18:] + after[:14]):
        return True
    if reject_context and re.match(r"\s*етр", after, re.IGNORECASE):
        return True
    surface, value = offer(span.text)
    if value is None:
        return True
    has_unit = bool(_MILLION.search(surface) or _THOUSAND.search(surface))
    offered = bool(_OFFER.search(before) or _OFFER_AFTER.search(after) or _mostly_price(text, span))
    if reject_bare and not has_unit and not offered:
        return True
    if reject_context and not has_unit and 1900 <= value <= 2030:
        return True
    return reject_context and round(value) in seller_values and not offered


def _mostly_price(text: str, span: Span) -> bool:
    rest = text[: span.start] + text[span.end :]
    rest = _FILLER.sub(" ", rest)
    letters = re.sub(r"[^0-9A-Za-zА-Яа-яЁё]+", "", rest)
    return len(letters) <= 8
