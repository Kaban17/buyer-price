from buyer_price.classify import candidate_rows, decide, span_label
from buyer_price.load import Chat, Message
from buyer_price.metric import NONE


def _chat(*buyer: str, seller: tuple[str, ...] = (), gold: str = NONE, vertical: str = "Goods") -> Chat:
    messages = [Message(side=False, text=text) for text in buyer]
    messages += [Message(side=True, text=text) for text in seller]
    return Chat(chat_id="1", vertical=vertical, messages=tuple(messages), target=gold)


def test_lower_bid_is_left_out_of_training():
    chat = _chat("За 10к заберу", "За 12к заберу", gold="12к")
    labels = {row.surface: row.label for row in candidate_rows(chat)}
    assert labels["12к"] == 1
    assert labels["10к"] is None


def test_higher_number_than_the_target_is_negative():
    chat = _chat("За 10к заберу. Ещё 15к не смотрю", gold="10к")
    labels = {row.surface: row.label for row in candidate_rows(chat)}
    assert labels["10к"] == 1
    assert labels["15к"] == 0


def test_same_number_in_another_spelling_is_negative():
    assert span_label("12000", "12к", 12000) == 0
    assert span_label("12к", "12к", 12000) == 1


def test_none_chat_labels_every_span_negative():
    chat = _chat("Доставка 500, заберу завтра", gold=NONE)
    rows = candidate_rows(chat)
    assert rows
    assert all(row.label == 0 for row in rows)


def test_refusal_feature_stays_inside_the_clause():
    chat = _chat("За 4000 не готов, 3000 дам", gold="3000")
    rows = {row.surface: row for row in candidate_rows(chat)}
    assert rows["4000"].dense[2] == 1.0
    assert rows["3000"].dense[2] == 0.0


def test_seller_echo_uses_only_earlier_turns():
    after = Chat(
        chat_id="1",
        vertical="Goods",
        messages=(
            Message(side=True, text="Отдам за 14к"),
            Message(side=False, text="За 14к заберу"),
        ),
        target="14к",
    )
    before = Chat(
        chat_id="1",
        vertical="Goods",
        messages=(
            Message(side=False, text="За 14к заберу"),
            Message(side=True, text="14к мало"),
        ),
        target="14к",
    )
    assert candidate_rows(after)[0].dense[3] == 1.0
    assert candidate_rows(before)[0].dense[3] == 0.0


def test_word_span_is_a_candidate_only_when_asked():
    chat = _chat("Возьму за пятьсот тысяч", gold="пятьсот тысяч")
    assert candidate_rows(chat) == []
    rows = candidate_rows(chat, words=True)
    assert [(row.surface, row.value, row.label) for row in rows] == [("пятьсот тысяч", 500_000, 1)]


def test_bare_words_do_not_add_candidates():
    chat = _chat("два часа и пять штук", gold=NONE)
    assert candidate_rows(chat, words=True) == []


def test_threshold_drops_a_weak_larger_number():
    items = [
        (10000, 0, 0, "10к", 0.9),
        (15000, 0, 10, "15к", 0.2),
    ]
    assert decide(items, 0.5) == "10к"
    assert decide(items, 0.95) == NONE
