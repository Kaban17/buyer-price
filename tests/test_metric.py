import csv
import json
from pathlib import Path

import pytest

from buyer_price.load import load_chats
from buyer_price.metric import macro_f1

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# Пример из условия, раздел «Товары».
GOODS_EXAMPLE = [
    ("Goods", "13 тысяч", "13 тысяч"),
    ("Goods", "NONE", "1 лям"),
    ("Goods", "8.5к", "8к"),
    ("Goods", "шесть сотен", "NONE"),
    ("Goods", "NONE", "NONE"),
]


def test_goods_example_is_one_third():
    score = macro_f1(GOODS_EXAMPLE)
    goods = score.by_vertical["Goods"]
    assert (goods.c, goods.p, goods.t) == (1, 3, 3)
    assert goods.f1 == pytest.approx(1 / 3)


def test_macro_example_from_the_statement():
    rows = list(GOODS_EXAMPLE)
    rows += [("Transport", "100", "100")]
    rows += [("Realty", "10", "10"), ("Realty", "20", "21")]
    rows += [("Services", "5", "5"), ("Services", "8", "9")]
    score = macro_f1(rows)
    assert score.by_vertical["Transport"].f1 == pytest.approx(1)
    assert score.by_vertical["Realty"].f1 == pytest.approx(0.5)
    assert score.by_vertical["Services"].f1 == pytest.approx(0.5)
    assert score.macro_f1 == pytest.approx((1 / 3 + 1 + 0.5 + 0.5) / 4)


def test_both_none_does_not_change_counts():
    base = macro_f1([("Goods", "10", "10")])
    with_none = macro_f1([("Goods", "10", "10"), ("Goods", "NONE", "NONE")])
    assert base.by_vertical["Goods"] == with_none.by_vertical["Goods"]


def test_different_text_increases_p_and_t_but_not_c():
    score = macro_f1([("Goods", "13 тысяч", "13000")])
    goods = score.by_vertical["Goods"]
    assert (goods.c, goods.p, goods.t) == (0, 1, 1)
    assert goods.f1 == 0


def test_empty_prediction_is_not_none():
    missed = macro_f1([("Goods", "500", "")])
    extra = macro_f1([("Goods", "NONE", "")])
    assert (missed.by_vertical["Goods"].c, missed.by_vertical["Goods"].p, missed.by_vertical["Goods"].t) == (0, 1, 1)
    assert (extra.by_vertical["Goods"].c, extra.by_vertical["Goods"].p, extra.by_vertical["Goods"].t) == (0, 1, 0)


def test_empty_vertical_scores_zero_and_stays_in_the_average():
    score = macro_f1([("Goods", "10", "10")])
    assert score.by_vertical["Transport"].f1 == 0
    assert score.macro_f1 == pytest.approx(0.25)


def test_unknown_vertical_is_rejected():
    with pytest.raises(ValueError):
        macro_f1([("Jobs", "10", "10")])


def test_load_splits_have_the_expected_shape():
    expected = {"train.csv": 19876, "val.csv": 3621, "test.csv": 3349}
    for name, count in expected.items():
        chats = load_chats(DATA / name)
        assert len(chats) == count
        assert {chat.vertical for chat in chats} <= {"Goods", "Transport", "Realty", "Services"}
        assert all(isinstance(chat.chat_id, str) and chat.chat_id for chat in chats)
        assert all(isinstance(message.side, bool) for chat in chats for message in chat.messages)
        if name == "test.csv":
            assert all(chat.target is None for chat in chats)
        else:
            assert all(isinstance(chat.target, str) and chat.target for chat in chats)


def test_val_against_itself_scores_one():
    chats = load_chats(DATA / "val.csv")
    score = macro_f1([(chat.vertical, chat.target, chat.target) for chat in chats])
    assert score.macro_f1 == 1
    assert all(item.f1 == 1 for item in score.by_vertical.values())


def test_load_reads_messages_from_payload(tmp_path: Path):
    payload = [{"side": False, "text": "За 13 тысяч заберу"}, {"side": True, "text": "Нет"}]
    path = tmp_path / "tiny.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["chat_id", "vertical", "payload", "target"])
        writer.writeheader()
        writer.writerow(
            {
                "chat_id": "007",
                "vertical": "Goods",
                "payload": json.dumps(payload, ensure_ascii=False),
                "target": "13 тысяч",
            }
        )
    chats = load_chats(path)
    assert chats[0].chat_id == "007"
    assert chats[0].messages[0].side is False
    assert chats[0].messages[0].text == "За 13 тысяч заберу"
    assert chats[0].target == "13 тысяч"
