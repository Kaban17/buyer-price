import csv
import json
from pathlib import Path

from buyer_price.__main__ import write_answers
from buyer_price.load import load_chats

ROOT = Path(__file__).resolve().parents[1]


def test_comma_price_is_quoted(tmp_path: Path):
    source = tmp_path / "tiny.csv"
    payload = json.dumps([{"side": False, "text": "За 12,5к заберу"}], ensure_ascii=False)
    with source.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["chat_id", "vertical", "payload", "target"])
        writer.writerow(["007", "Goods", payload, "12,5к"])
    destination = tmp_path / "answer.csv"
    assert write_answers(source, destination) == 1
    raw = destination.read_text(encoding="utf-8")
    assert raw.startswith("chat_id,target_price\n")
    assert '"12,5к"' in raw
    with destination.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert rows == [["chat_id", "target_price"], ["007", "12,5к"]]


def test_answer_has_one_row_per_test_chat(tmp_path: Path):
    chats = load_chats(ROOT / "data" / "test.csv")
    destination = tmp_path / "answer.csv"
    assert write_answers(ROOT / "data" / "test.csv", destination) == len(chats)
    with destination.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == ["chat_id", "target_price"]
    assert [row[0] for row in rows[1:]] == [chat.chat_id for chat in chats]
    assert all(len(row) == 2 and row[1] for row in rows[1:])
