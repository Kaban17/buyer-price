"""Маленький энкодер: ставка это или нет.

Регексп находит фрагменты. Модель не пишет новый текст и не ищет начало и конец.
Среди ответов «да» берётся численный максимум, в файл пишется исходный кусок.
Порог выбирается на отложенной части train. val смотрится один раз.
Веса лежат в .cache и в git не входят.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from buyer_price.classify import Row, candidate_rows, decide
from buyer_price.load import Chat, load_chats
from buyer_price.metric import NONE, VERTICALS, macro_f1

BASE = "cointegrated/rubert-tiny2"
ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache" / "offer_encoder"
LIMIT = 512
EPOCHS = 2
BATCH = 8
LR = 2e-5
MARKER = "[P]"
END_MARKER = "[/P]"


def mark_span(text: str, start: int, surface: str) -> str:
    at = text.find(surface, max(0, start))
    if at < 0:
        at = text.find(surface)
    if at < 0:
        return text
    return f"{text[:at]} {MARKER} {surface} {END_MARKER} {text[at + len(surface):]}"


def render(chat: Chat, row: Row) -> str:
    parts = [chat.vertical]
    for index, message in enumerate(chat.messages):
        role = "продавец" if message.side else "покупатель"
        body = message.text.replace("\n", " ")
        if index == row.message_index and not message.side:
            body = mark_span(body, row.start, row.surface)
        parts.append(f"{role}: {body}")
    return " ".join(parts)


def clip_ids(ids: list[int], marker: int, limit: int, cls_id: int, sep_id: int) -> list[int]:
    """Окно вокруг метки фрагмента. Метка остаётся внутри, лишнее слева отрезается первым."""
    room = limit - 2
    if len(ids) <= room:
        return [cls_id, *ids, sep_id]
    try:
        at = ids.index(marker)
    except ValueError:
        return [cls_id, *ids[-room:], sep_id]
    start = max(0, at - (room * 3) // 4)
    end = start + room
    if end > len(ids):
        end = len(ids)
        start = max(0, end - room)
    if at < start or at >= end:
        start = max(0, min(at, len(ids) - room))
        end = start + room
    return [cls_id, *ids[start:end], sep_id]


def choose_encoded(chat: Chat) -> str:
    bundle = load_bundle()
    rows = candidate_rows(chat)
    if not rows:
        return NONE
    probs = _score_rows(bundle, chat, rows)
    items = [
        (row.value, row.message_index, row.start, row.surface, float(prob))
        for row, prob in zip(rows, probs)
    ]
    return decide(items, bundle["threshold"])


def load_bundle() -> dict:
    global _BUNDLE
    if _BUNDLE is None:
        model_path = CACHE / "model.pt"
        if not model_path.is_file():
            raise FileNotFoundError(f"нет {model_path}. Сначала: python -m buyer_price.encoder")
        torch = _torch()
        bundle = torch.load(model_path, map_location="cpu", weights_only=False)
        tokenizer, model = _build(bundle["state"])
        _BUNDLE = {"tokenizer": tokenizer, "model": model, "threshold": bundle["threshold"]}
    return _BUNDLE


_BUNDLE: dict | None = None


def train(train_path: str, val_path: str | None = None) -> dict:
    torch = _torch()
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    device = _device(torch)
    print(f"device {device}", flush=True)
    chats = load_chats(train_path)
    grouped = [(chat, candidate_rows(chat)) for chat in chats]
    holdout, fit_index = _split(chats)
    print(f"обучение {len(fit_index)} чатов, порог на {len(holdout)}", flush=True)
    tokenizer, model = _build(None)
    model.to(device)
    train_items = _collect(tokenizer, grouped, fit_index, labeled_only=True)
    print(f"строк обучения {len(train_items)}", flush=True)
    pos = sum(item[1] for item in train_items)
    neg = max(len(train_items) - pos, 1)
    pos_weight = torch.tensor([neg / max(pos, 1)], device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    best_state = None
    best_threshold = 0.5
    best_macro = -1.0
    for epoch in range(EPOCHS):
        loss = _epoch(model, train_items, device, pos_weight, optimizer)
        state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        print("порог на отложенной части", flush=True)
        threshold, macro = _holdout_threshold(model, tokenizer, grouped, holdout, device)
        print(f"epoch {epoch + 1} loss {loss:.4f} holdout {macro:.3f} threshold {threshold:.2f}", flush=True)
        if macro > best_macro:
            best_macro = macro
            best_threshold = threshold
            best_state = state
        model.load_state_dict(state)
    assert best_state is not None
    model.load_state_dict(best_state)
    CACHE.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(CACHE)
    torch.save({"state": best_state, "threshold": best_threshold}, CACHE / "model.pt")
    global _BUNDLE
    _BUNDLE = {"tokenizer": tokenizer, "model": model, "threshold": best_threshold}
    print(f"saved {CACHE} holdout {best_macro:.3f}", flush=True)
    if val_path is not None:
        _print_val(val_path)
    return {"threshold": best_threshold, "holdout_macro": best_macro}


def main() -> None:
    train(str(ROOT / "data" / "train.csv"), str(ROOT / "data" / "val.csv"))


def _torch():
    import torch

    return torch


def _device(torch):
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _build(state):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(CACHE if (CACHE / "tokenizer_config.json").is_file() else BASE)
    if MARKER not in tokenizer.get_vocab():
        tokenizer.add_special_tokens({"additional_special_tokens": [MARKER, END_MARKER]})
    tokenizer.model_max_length = 10**9
    encoder = AutoModel.from_pretrained(BASE)
    encoder.resize_token_embeddings(len(tokenizer))
    hidden = encoder.config.hidden_size

    class Scorer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            self.drop = torch.nn.Dropout(0.1)
            self.out = torch.nn.Linear(hidden, 1)

        def forward(self, input_ids, attention_mask):
            hidden_state = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            return self.out(self.drop(hidden_state[:, 0])).reshape(-1)

    model = Scorer()
    if state is not None:
        model.load_state_dict(state)
    return tokenizer, model


def _split(chats: list[Chat]) -> tuple[np.ndarray, np.ndarray]:
    labels = np.array([0 if (chat.target or "") == NONE else 1 for chat in chats])
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    fit_index, holdout = next(splitter.split(np.zeros(len(chats)), labels))
    return holdout, fit_index


def _collect(tokenizer, grouped, indices, labeled_only: bool) -> list[tuple[list[int], int]]:
    marker_id = tokenizer.convert_tokens_to_ids(MARKER)
    items: list[tuple[list[int], int]] = []
    clipped = 0
    for index in indices:
        chat, rows = grouped[int(index)]
        for row in rows:
            if labeled_only and row.label is None:
                continue
            text = render(chat, row)
            raw = tokenizer.encode(text, add_special_tokens=False)
            ids = clip_ids(raw, marker_id, LIMIT, tokenizer.cls_token_id, tokenizer.sep_token_id)
            if len(raw) + 2 > LIMIT:
                clipped += 1
            label = 0 if row.label is None else int(row.label)
            items.append((ids, label))
    if items:
        print(f"обрезано окон {clipped} из {len(items)}", flush=True)
    return items


def _epoch(model, items, device, pos_weight, optimizer) -> float:
    import torch

    model.train()
    order = list(range(len(items)))
    random.shuffle(order)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    total = 0.0
    seen = 0
    optimizer.zero_grad(set_to_none=True)
    for step, start in enumerate(range(0, len(order), BATCH), start=1):
        batch = [items[index] for index in order[start : start + BATCH]]
        ids, mask, labels = _pad(batch, device)
        logits = model(ids, mask)
        loss = loss_fn(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        total += float(loss.detach()) * len(batch)
        seen += len(batch)
        if step % 200 == 0:
            print(f"  step {step} loss {total / seen:.4f}", flush=True)
    return total / max(seen, 1)


def _pad(batch, device):
    import torch

    width = max(len(ids) for ids, _label in batch)
    ids = torch.zeros(len(batch), width, dtype=torch.long, device=device)
    mask = torch.zeros(len(batch), width, dtype=torch.long, device=device)
    labels = torch.zeros(len(batch), dtype=torch.float, device=device)
    for index, (tokens, label) in enumerate(batch):
        ids[index, : len(tokens)] = torch.tensor(tokens, dtype=torch.long)
        mask[index, : len(tokens)] = 1
        labels[index] = float(label)
    return ids, mask, labels


def _holdout_threshold(model, tokenizer, grouped, holdout, device) -> tuple[float, float]:
    scores = _predict_grouped(model, tokenizer, grouped, holdout, device)
    return _best_threshold(grouped, holdout, scores)


def _predict_grouped(model, tokenizer, grouped, indices, device) -> dict[int, np.ndarray]:
    import torch

    model.eval()
    marker_id = tokenizer.convert_tokens_to_ids(MARKER)
    encoded: list[list[int]] = []
    owners: list[tuple[int, int]] = []
    for index in indices:
        index = int(index)
        chat, rows = grouped[index]
        owners.append((index, len(rows)))
        for row in rows:
            raw = tokenizer.encode(render(chat, row), add_special_tokens=False)
            encoded.append(clip_ids(raw, marker_id, LIMIT, tokenizer.cls_token_id, tokenizer.sep_token_id))
    probs: list[float] = []
    with torch.no_grad():
        for start in range(0, len(encoded), BATCH):
            chunk = encoded[start : start + BATCH]
            ids, mask, _labels = _pad([(item, 0) for item in chunk], device)
            logits = model(ids, mask)
            probs.extend(torch.sigmoid(logits).detach().cpu().tolist())
    out: dict[int, np.ndarray] = {}
    cursor = 0
    for index, count in owners:
        out[index] = np.array(probs[cursor : cursor + count], dtype=np.float64)
        cursor += count
    return out


def _best_threshold(grouped, indices, scores: dict[int, np.ndarray]) -> tuple[float, float]:
    best_threshold = 0.5
    best_macro = -1.0
    for step in range(2, 99, 2):
        threshold = step / 100
        built = []
        for index in indices:
            index = int(index)
            chat, rows = grouped[index]
            row_scores = scores[index]
            items = [
                (row.value, row.message_index, row.start, row.surface, float(score))
                for row, score in zip(rows, row_scores)
            ]
            built.append((chat.vertical, chat.target or "", decide(items, threshold)))
        macro = macro_f1(built).macro_f1
        if macro > best_macro:
            best_macro = macro
            best_threshold = threshold
    return best_threshold, best_macro


def _print_val(path: str) -> None:
    chats = load_chats(path)
    built = [(chat.vertical, chat.target or "", choose_encoded(chat)) for chat in chats]
    score = macro_f1(built)
    print(f"val macro {score.macro_f1:.3f}", flush=True)
    for name in VERTICALS:
        item = score.by_vertical[name]
        print(f"  {name} {item.f1:.3f} C={item.c} P={item.p} T={item.t}", flush=True)


def _score_rows(bundle, chat: Chat, rows: list[Row]) -> np.ndarray:
    import torch

    tokenizer = bundle["tokenizer"]
    model = bundle["model"]
    device = next(model.parameters()).device
    marker_id = tokenizer.convert_tokens_to_ids(MARKER)
    encoded = []
    for row in rows:
        raw = tokenizer.encode(render(chat, row), add_special_tokens=False)
        encoded.append(clip_ids(raw, marker_id, LIMIT, tokenizer.cls_token_id, tokenizer.sep_token_id))
    probs: list[float] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(encoded), BATCH):
            ids, mask, _labels = _pad([(item, 0) for item in encoded[start : start + BATCH]], device)
            logits = model(ids, mask)
            probs.extend(torch.sigmoid(logits).detach().cpu().tolist())
    return np.array(probs, dtype=np.float64)


if __name__ == "__main__":
    main()
