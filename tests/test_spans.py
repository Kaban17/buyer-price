from buyer_price.load import Chat, Message, load_chats
from buyer_price.select import to_number
from buyer_price.spans import buyer_spans, covers, find_spans
from buyer_price.words import word_spans

DATA_VAL = "data/val.csv"


def _texts(text: str) -> list[str]:
    return [span.text for span in find_spans(text)]


def test_statement_amounts_keep_their_spelling():
    assert "12 тысяч" in _texts("За 12 тысяч заберу.")
    assert "13 тысяч" in _texts("Ну максимум 13 тысяч.")
    assert "12,5к" in _texts("За 12,5к заберу")
    assert "200.000" in _texts("Машина до 200.000")
    assert "10т" in _texts("бюджет 10т")
    assert "130 тысяч" in _texts("Максимум 130 тысяч наскребу")


def test_cue_words_stay_outside_the_span():
    spans = _texts("Ну максимум 13 тысяч.")
    assert spans == ["13 тысяч"]
    spans = _texts("За 12,5к заберу")
    assert spans == ["12,5к"]
    spans = _texts("бюджет около 65к")
    assert spans == ["65к"]


def test_split_numbers_stay_one_span():
    assert "1 млн 50" in _texts("бюджет 1 млн 50")
    assert "5300 000" in _texts("отдам 5300 000")
    assert "1мл" in _texts("за 1мл отдам")
    assert "700 тыс. Руб" in _texts("беру 700 тыс. Руб")


def test_newline_does_not_join_a_second_price():
    assert _texts("бюджет 10 млн\n6 комнат") == ["10 млн", "6"]
    assert _texts("до 1400.\nК сожалению, нет") == ["1400"]


def test_abbreviation_dot_stays_in_the_span():
    assert _texts("беру 5 т. завтра") == ["5 т."]
    assert _texts("40 т.") == ["40 т."]
    assert _texts("это 1,5 т. примерно") == ["1,5 т."]
    assert _texts("300т.") == ["300т."]
    assert _texts("1,6 мил.") == ["1,6 мил."]
    assert _texts("1150т.р.интереснр") == ["1150т.р."]
    assert _texts("Ну максимум 13 тысяч.") == ["13 тысяч"]


def test_ordinary_words_are_not_prices():
    assert find_spans("Привет, завтра заберу, доставка возможна") == []


def test_seller_messages_are_skipped():
    chat = Chat(
        chat_id="1",
        vertical="Goods",
        messages=(
            Message(side=False, text="За 12 тысяч заберу."),
            Message(side=True, text="Могу за 14."),
            Message(side=False, text="Ну максимум 13 тысяч."),
        ),
        target="13 тысяч",
    )
    texts = [span.text for span in buyer_spans(chat)]
    assert texts == ["12 тысяч", "13 тысяч"]
    assert covers(buyer_spans(chat), "13 тысяч")


def test_word_prices_keep_their_spelling_and_number():
    assert find_spans("За пятьсот тысяч заберу") == []
    assert [span.text for span in word_spans("За пятьсот тысяч заберу")] == ["пятьсот тысяч"]
    assert to_number("пятьсот тысяч") == 500_000
    assert to_number("два миллиона") == 2_000_000
    assert to_number("полтора ляма") == 1_500_000
    assert to_number("двести пятьдесят") == 250
    assert to_number("сотку") == 100
    assert to_number("сотка") == 100
    assert to_number("полтинник") == 50
    assert to_number("полтинника") == 50
    assert to_number("косарь") == 1_000
    assert to_number("косаря") == 1_000
    assert to_number("косарей") == 1_000
    assert to_number("лям") == 1_000_000
    assert to_number("ляма") == 1_000_000
    assert to_number("лямов") == 1_000_000
    assert to_number("два косаря") == 2_000
    assert to_number("пять тысяч рублей") == 5_000
    assert [span.text for span in word_spans("пять тысяч рублей")] == ["пять тысяч рублей"]


def test_small_cardinals_and_car_models_are_not_prices():
    for text in (
        "два",
        "пять",
        "два часа",
        "пять штук",
        "десятку",
        "пятерку",
        "семерку",
        "шестерку",
        "полтора",
    ):
        assert word_spans(text) == []
        assert to_number(text) is None


def test_word_number_does_not_cross_a_newline():
    assert [span.text for span in word_spans("пять\nтысяч")] == []


def test_val_buyer_prices_are_mostly_covered():
    chats = load_chats(DATA_VAL)
    considered = []
    missed = []
    for chat in chats:
        if not chat.target or chat.target == "NONE":
            continue
        buyer = "\n".join(message.text for message in chat.messages if not message.side)
        if chat.target not in buyer:
            continue
        considered.append(chat)
        if not covers(buyer_spans(chat), chat.target):
            missed.append(chat.target)
    miss_rate = len(missed) / len(considered)
    print(f"val targets inside buyer text: {len(considered)}, missed: {len(missed)}, share: {miss_rate:.3%}")
    assert miss_rate <= 0.05
