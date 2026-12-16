from buyer_price.encoder import _split, clip_ids, mark_span, render
from buyer_price.load import Chat, Message
from buyer_price.classify import candidate_rows


def test_mark_wraps_the_buyer_span():
    assert mark_span("За 12к заберу", 3, "12к") == "За  [P] 12к [/P]  заберу"


def test_render_keeps_the_seller_as_context():
    chat = Chat(
        chat_id="1",
        vertical="Goods",
        messages=(
            Message(side=True, text="Могу за 14."),
            Message(side=False, text="За 12к заберу"),
        ),
        target="12к",
    )
    row = candidate_rows(chat)[0]
    text = render(chat, row)
    assert text.startswith("Goods ")
    assert "продавец: Могу за 14." in text
    assert "[P] 12к [/P]" in text
    assert "покупатель:" in text


def test_split_keeps_the_threshold_on_the_smaller_part():
    chats = [
        Chat(str(i), "Goods", (Message(side=False, text="10"),), "NONE" if i % 3 else "10")
        for i in range(30)
    ]
    holdout, fit_index = _split(chats)
    assert len(fit_index) > len(holdout)
    assert len(fit_index) + len(holdout) == len(chats)


def test_clip_keeps_the_marker_inside_the_window():
    marker = 7
    ids = list(range(1000))
    ids[900] = marker
    window = clip_ids(ids, marker, 32, cls_id=1, sep_id=2)
    assert window[0] == 1
    assert window[-1] == 2
    assert len(window) == 32
    assert marker in window
