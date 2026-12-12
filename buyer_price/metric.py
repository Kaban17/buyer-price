"""Макро-F1 по четырём вертикалям, как в условии Stepik."""

from __future__ import annotations

from dataclasses import dataclass

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"


@dataclass(frozen=True)
class VerticalScore:
    f1: float
    c: int
    p: int
    t: int


@dataclass(frozen=True)
class MacroScore:
    macro_f1: float
    by_vertical: dict[str, VerticalScore]


def macro_f1(rows: list[tuple[str, str, str]]) -> MacroScore:
    """По каждой строке (vertical, gold, pred) считает макро-F1.

    Пустая строка не равна NONE: это ошибка формата и она входит в P.
    Совпадение цены посимвольное. Оба NONE не меняют счётчики.
    Вертикаль без цен даёт F1 = 0 и всё равно весит 1/4.
    """
    buckets: dict[str, list[tuple[str, str]]] = {name: [] for name in VERTICALS}
    for vertical, gold, pred in rows:
        if vertical not in buckets:
            raise ValueError(f"unknown vertical {vertical!r}")
        buckets[vertical].append((gold, pred))

    by_vertical = {name: _score(pairs) for name, pairs in buckets.items()}
    average = sum(item.f1 for item in by_vertical.values()) / len(VERTICALS)
    return MacroScore(macro_f1=average, by_vertical=by_vertical)


def _score(pairs: list[tuple[str, str]]) -> VerticalScore:
    c = p = t = 0
    for gold, pred in pairs:
        pred_is_none = pred == NONE
        gold_is_none = gold == NONE
        if pred_is_none and gold_is_none:
            continue
        if not pred_is_none:
            p += 1
        if not gold_is_none:
            t += 1
        if not pred_is_none and not gold_is_none and pred == gold:
            c += 1
    f1 = (2 * c / (p + t)) if (p + t) else 0.0
    return VerticalScore(f1=f1, c=c, p=p, t=t)
