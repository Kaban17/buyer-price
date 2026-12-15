from buyer_price.load import Chat, Message, load_chats
from buyer_price.metric import macro_f1
from buyer_price.select import choose, choose_max, to_number


def _chat(*buyer: str, seller: tuple[str, ...] = (), vertical: str = "Goods") -> Chat:
    messages = []
    for text in buyer:
        messages.append(Message(side=False, text=text))
    for text in seller:
        messages.append(Message(side=True, text=text))
    return Chat(chat_id="1", vertical=vertical, messages=tuple(messages), target=None)


def test_higher_offer_keeps_its_spelling():
    chat = _chat("За 12 тысяч заберу.", "Ну максимум 13 тысяч.")
    assert choose(chat) == "13 тысяч"


def test_range_returns_the_upper_bound_as_written():
    assert choose(_chat("готов отдать 35-40")) == "40"
    assert choose(_chat("беру 3,7-3,8")) == "3,8"


def test_seller_price_alone_is_none():
    chat = _chat("Дорого", seller=("Могу за 14.",))
    assert choose(chat) == "NONE"


def test_delivery_is_not_the_purchase_price():
    assert choose(_chat("За 500 заберу, доставка 300")) == "500"


def test_older_method_keeps_the_larger_delivery_number():
    chat = _chat("За 500 заберу, доставка 3000")
    assert choose_max(chat) == "3000"
    assert choose(chat) == "500"


def test_units_change_only_the_comparison():
    assert to_number("12,5к") == 12500
    assert to_number("2,8 млн") == 2_800_000
    assert to_number("13 тысяч") == 13000
    assert choose(_chat("За 12,5к заберу", "Ну максимум 13 тысяч")) == "13 тысяч"


def test_val_macro_f1():
    chats = load_chats("data/val.csv")
    rows = [(chat.vertical, chat.target, choose(chat)) for chat in chats]
    score = macro_f1(rows)
    false_prices = sum(1 for _, gold, pred in rows if gold == "NONE" and pred != "NONE")
    none_golds = sum(1 for _, gold, _ in rows if gold == "NONE")
    print(f"macro {score.macro_f1:.3f}")
    for name, item in score.by_vertical.items():
        print(f"  {name} {item.f1:.3f} C={item.c} P={item.p} T={item.t}")
    print(f"false prices {false_prices}/{none_golds}")
    assert score.macro_f1 > 0
