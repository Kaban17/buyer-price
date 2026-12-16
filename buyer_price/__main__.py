"""Собрать answer.csv по test.csv."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

from buyer_price.load import load_chats
from buyer_price.select import choose_answer


def write_answers(source: Path, destination: Path) -> int:
    chats = load_chats(source)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["chat_id", "target_price"])
        for chat in chats:
            writer.writerow([chat.chat_id, choose_answer(chat)])
    return len(chats)


def main(argv: list[str]) -> None:
    if len(argv) != 3:
        print("usage: python -m buyer_price data/test.csv answer.csv", file=sys.stderr)
        raise SystemExit(2)
    count = write_answers(Path(argv[1]), Path(argv[2]))
    print(f"{count} rows -> {argv[2]}")


if __name__ == "__main__":
    main(sys.argv)
