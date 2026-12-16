"""Разбор ошибок текущего способа на val.

Печатает макро-F1, F1 по вертикалям и до 30 ошибок по типам.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

from buyer_price.load import Chat, load_chats
from buyer_price.metric import NONE, VERTICALS, macro_f1
from buyer_price.select import _REJECT, choose_answer, offer
from buyer_price.spans import find_spans

ROOT = Path(__file__).resolve().parents[1]
_LIMIT = 30


def classify(chat: Chat, pred: str) -> str:
    gold = chat.target or ""
    if gold == pred:
        return ""
    if gold != NONE and not any(char.isdigit() for char in gold):
        return "пропуск словесной суммы"
    surfaces = _buyer_surfaces(chat)
    if gold != NONE and pred != NONE and gold in surfaces and pred in surfaces:
        return "неверный выбор из двух сумм"
    if pred != NONE and any(pred in message.text for message in chat.messages if message.side):
        return "цена продавца"
    if pred != NONE and _near_foreign_money(chat, pred):
        return "доставка или скидка"
    if gold != NONE and pred == NONE:
        return "пропуск"
    if gold == NONE and pred != NONE:
        return "лишняя цена"
    return "другой текст"


def report(path: Path, limit: int = _LIMIT) -> str:
    chats = load_chats(path)
    rows = []
    counts: Counter[str] = Counter()
    examples: dict[str, list[str]] = defaultdict(list)
    for chat in chats:
        pred = choose_answer(chat)
        gold = chat.target or ""
        rows.append((chat.vertical, gold, pred))
        kind = classify(chat, pred)
        if not kind:
            continue
        counts[kind] += 1
        if len(examples[kind]) < 8:
            examples[kind].append(_line(chat, gold, pred))
    score = macro_f1(rows)
    lines = [f"macro {score.macro_f1:.3f}"]
    for name in VERTICALS:
        item = score.by_vertical[name]
        lines.append(f"{name} {item.f1:.3f} C={item.c} P={item.p} T={item.t}")
    lines.append("ошибки")
    for kind, count in counts.most_common():
        lines.append(f"  {kind}: {count}")
    shown = 0
    for kind, _count in counts.most_common():
        for line in examples[kind]:
            if shown >= limit:
                break
            lines.append(f"{kind} | {line}")
            shown += 1
    return "\n".join(lines)


def _buyer_surfaces(chat: Chat) -> set[str]:
    found = set()
    for index, message in enumerate(chat.messages):
        if message.side:
            continue
        for span in find_spans(message.text, message_index=index):
            surface, _value = offer(span.text)
            found.add(surface)
            found.add(span.text)
    return found


def _near_foreign_money(chat: Chat, pred: str) -> bool:
    for message in chat.messages:
        if message.side or pred not in message.text:
            continue
        start = message.text.find(pred)
        window = message.text[max(0, start - 18) : start + len(pred) + 14]
        if _REJECT.search(window):
            return True
    return False


def _line(chat: Chat, gold: str, pred: str) -> str:
    buyer = " ".join(message.text.replace("\n", " ") for message in chat.messages if not message.side)
    buyer = re.sub(r"\s+", " ", buyer)[:140]
    return f"{chat.chat_id} gold={gold} pred={pred} | {buyer}"


def main() -> None:
    print(report(ROOT / "data" / "val.csv"))


if __name__ == "__main__":
    main()
