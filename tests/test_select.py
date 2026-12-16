from buyer_price.load import Chat, Message, load_chats
from buyer_price.metric import macro_f1
from buyer_price.select import (
    choose,
    choose_answer,
    choose_max,
    choose_refusal,
    choose_refusal_transport,
    choose_seller_echo,
    choose_transport_bare,
    to_number,
)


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


def test_refusal_drops_the_declined_sum():
    chat = _chat("За 3000 заберу.", "За 4000 не готов")
    assert choose(chat) == "4000"
    assert choose_refusal(chat) == "3000"


def test_refusal_keeps_a_sum_the_buyer_still_takes():
    assert choose_refusal(_chat("За 4000 не готов был, заберу")) == "4000"


def test_expensive_alone_does_not_cancel_the_offer():
    assert choose_refusal(_chat("Дорого. За 4000 максимум")) == "4000"


def test_transport_keeps_a_bare_number_among_other_words():
    text = "650 сделайте пожалуйста, заберу завтра"
    assert choose(_chat(text, vertical="Transport")) == "NONE"
    assert choose_transport_bare(_chat(text, vertical="Transport")) == "650"
    assert choose_transport_bare(_chat(text, vertical="Goods")) == "NONE"
    assert choose_transport_bare(_chat(text, vertical="Services")) == "NONE"
    assert choose_transport_bare(_chat(text, vertical="Realty")) == "NONE"


def test_seller_echo_needs_acceptance():
    echo = _chat("за 14", seller=("Могу за 14.",))
    assert choose(echo) == "14"
    assert choose_seller_echo(echo) == "NONE"
    agreed = _chat("14 заберу", seller=("Могу за 14.",))
    assert choose_seller_echo(agreed) == "14"
    later = _chat(
        "ладно ок смотрите 14 тысяч если что напишу позже вечером",
        seller=("Цена 14 тысяч.",),
    )
    assert choose(later) == "NONE"
    assert choose_seller_echo(later) == "14 тысяч"


def test_answer_combines_the_filters_that_rose_on_val():
    refused = _chat("За 3000 заберу.", "За 4000 не готов")
    bare = _chat("650 сделайте пожалуйста, заберу завтра", vertical="Transport")
    assert choose_refusal_transport(refused) == "3000"
    assert choose_refusal_transport(bare) == "650"
    assert choose_answer is choose_refusal_transport


def test_val_macro_f1():
    chats = load_chats("data/val.csv")
    rows = [(chat.vertical, chat.target, choose(chat)) for chat in chats]
    answer_rows = [(chat.vertical, chat.target, choose_answer(chat)) for chat in chats]
    score = macro_f1(rows)
    answer_score = macro_f1(answer_rows)
    false_prices = sum(1 for _, gold, pred in rows if gold == "NONE" and pred != "NONE")
    none_golds = sum(1 for _, gold, _ in rows if gold == "NONE")
    print(f"macro {score.macro_f1:.3f}")
    print(f"answer {answer_score.macro_f1:.3f}")
    for name, item in answer_score.by_vertical.items():
        print(f"  {name} {item.f1:.3f} C={item.c} P={item.p} T={item.t}")
    print(f"false prices {false_prices}/{none_golds}")
    assert score.macro_f1 > 0
    assert answer_score.macro_f1 >= score.macro_f1
