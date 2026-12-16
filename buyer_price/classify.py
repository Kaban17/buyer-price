"""Классификатор фрагментов: ставка покупателя или нет.

Регексп по-прежнему находит фрагменты. Модель только отвечает «да» или «нет».
Среди ответов «да» берётся численный максимум, в файл пишется исходный текст.
Обучение и порог считаются только по train. Веса лежат в .cache и в git не входят.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from buyer_price.load import Chat, load_chats
from buyer_price.metric import NONE, VERTICALS, macro_f1
from buyer_price.select import (
    _FILLER,
    _MILLION,
    _OFFER,
    _OFFER_AFTER,
    _REFUSAL,
    _THOUSAND,
    offer,
    to_number,
)
from buyer_price.spans import Span, find_spans, merge_spans
from buyer_price.words import word_has_unit, word_spans, word_value

CACHE = Path(__file__).resolve().parents[1] / ".cache" / "offer_clf.joblib"
WORDS_CACHE = CACHE.with_name("offer_clf_words.joblib")
_CLAUSE = re.compile(
    r"(?<!\d),(?!\d)|[.;]|\n|(?<!\w)но(?!\w)|(?<!\w)а(?!\w)",
    re.IGNORECASE,
)
_WORD = re.compile(r"[0-9A-Za-zА-Яа-яЁё]+")
_MODEL: dict | None = None


@dataclass(frozen=True)
class Row:
    chat_id: str
    vertical: str
    gold: str
    surface: str
    value: float
    message_index: int
    start: int
    dense: tuple[float, ...]
    window: str
    label: int | None


def span_label(gold: str, surface: str, value: float) -> int | None:
    """1 — этот текст и есть эталон. 0 — точно не он. None — не учить на этой строке.

    Меньшая сумма в чате, где эталон больше, не учится как «это не ставка».
    Большая, чем эталон, учится как ноль: иначе эталоном была бы она.
    """
    if gold == NONE:
        return 0
    if surface == gold:
        return 1
    gold_value = to_number(gold)
    if gold_value is None or _same_number(value, gold_value):
        return 0
    if value > gold_value:
        return 0
    return None


def candidate_rows(chat: Chat, words: bool = False) -> list[Row]:
    gold = chat.target or ""
    rows: list[Row] = []
    earlier: set[int] = set()
    messages = chat.messages
    for index, message in enumerate(messages):
        if message.side:
            earlier |= _message_values(message.text, index, words)
            continue
        spans = find_spans(message.text, message_index=index)
        if words:
            spans = merge_spans(spans, word_spans(message.text, message_index=index))
        for span in spans:
            surface, value = offer(span.text)
            if value is None:
                continue
            rows.append(
                Row(
                    chat_id=chat.chat_id,
                    vertical=chat.vertical,
                    gold=gold,
                    surface=surface,
                    value=value,
                    message_index=index,
                    start=span.start,
                    dense=_dense(chat, message.text, span, surface, value, earlier),
                    window=_window(message.text, span),
                    label=span_label(gold, surface, value),
                )
            )
    return rows


def decide(items: list[tuple[float, int, int, str, float]], threshold: float) -> str:
    kept = [item[:4] for item in items if item[4] >= threshold]
    if not kept:
        return NONE
    return max(kept)[3]


def choose_classified(chat: Chat) -> str:
    model = load_model()
    rows = candidate_rows(chat, words=bool(model.get("words")))
    if not rows:
        return NONE
    probs = _score(model, rows)
    items = [
        (row.value, row.message_index, row.start, row.surface, float(prob))
        for row, prob in zip(rows, probs)
    ]
    return decide(items, model["threshold"])


def load_model() -> dict:
    global _MODEL
    if _MODEL is None:
        if not CACHE.is_file():
            raise FileNotFoundError(
                f"нет {CACHE}. Сначала: python -m buyer_price.classify"
            )
        _MODEL = joblib.load(CACHE)
    return _MODEL


def train(train_path: str, val_path: str | None = None, words: bool = False) -> dict:
    chats = load_chats(train_path)
    print(f"чаты {len(chats)}", flush=True)
    grouped = [(chat, candidate_rows(chat, words=words)) for chat in chats]
    labeled = sum(row.label is not None for _, rows in grouped for row in rows)
    print(f"фрагменты {sum(len(rows) for _, rows in grouped)}, в обучении {labeled}", flush=True)
    folds = _folds(chats)
    oof_lr: list[np.ndarray | None] = [None] * len(chats)
    for fold, (train_idx, test_idx) in enumerate(folds, start=1):
        print(f"fold {fold}/{len(folds)}", flush=True)
        train_rows = [row for index in train_idx for row in grouped[index][1]]
        word, char, logreg = _fit_logreg(train_rows)
        for index in test_idx:
            rows = grouped[index][1]
            oof_lr[index] = _logreg_proba(word, char, logreg, rows, _dense_matrix(rows))
    oof_hgb: list[np.ndarray | None] = [None] * len(chats)
    for _fold, (train_idx, test_idx) in enumerate(folds, start=1):
        known = {int(index): oof_lr[int(index)] for index in train_idx}
        hgb = _fit_hgb(grouped, [int(index) for index in train_idx], known)
        for index in test_idx:
            index = int(index)
            scores = oof_lr[index]
            assert scores is not None
            oof_hgb[index] = _hgb_proba(hgb, grouped[index][1], scores)
    lr_threshold, lr_macro = _best_threshold(grouped, oof_lr)
    hgb_threshold, hgb_macro = _best_threshold(grouped, oof_hgb)
    print(f"oof logreg {lr_macro:.3f} threshold {lr_threshold:.2f}", flush=True)
    print(f"oof boosting {hgb_macro:.3f} threshold {hgb_threshold:.2f}", flush=True)
    kind = "boosting" if hgb_macro > lr_macro else "logreg"
    threshold = hgb_threshold if kind == "boosting" else lr_threshold
    all_rows = [row for _, rows in grouped for row in rows]
    word, char, logreg = _fit_logreg(all_rows)
    hgb_rows: list[Row] = []
    hgb_scores: list[float] = []
    for index, (_chat, rows) in enumerate(grouped):
        scores = oof_lr[index]
        assert scores is not None
        for row, score in zip(rows, scores):
            if row.label is None:
                continue
            hgb_rows.append(row)
            hgb_scores.append(float(score))
    hgb = _fit_hgb_rows(hgb_rows, hgb_scores)
    model = {
        "word": word,
        "char": char,
        "logreg": logreg,
        "hgb": hgb,
        "kind": kind,
        "threshold": threshold,
        "oof_macro": hgb_macro if kind == "boosting" else lr_macro,
        "words": words,
    }
    cache = WORDS_CACHE if words else CACHE
    cache.parent.mkdir(exist_ok=True)
    joblib.dump(model, cache)
    if not words:
        global _MODEL
        _MODEL = model
    print(f"saved {cache} kind {kind}", flush=True)
    if val_path is not None:
        if words:
            _print_val_model(val_path, model, words=True)
        else:
            _print_val(val_path)
    return model


def main() -> None:
    root = CACHE.parents[1]
    train(str(root / "data" / "train.csv"), str(root / "data" / "val.csv"))


def _folds(chats: list[Chat]) -> list[tuple[np.ndarray, np.ndarray]]:
    labels = np.array([0 if (chat.target or "") == NONE else 1 for chat in chats])
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    return list(splitter.split(np.zeros(len(chats)), labels))


def _fit_logreg(rows: list[Row]):
    labeled = [row for row in rows if row.label is not None]
    if not labeled or len({row.label for row in labeled}) < 2:
        raise RuntimeError("в фолде нет обоих классов")
    word = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=15000,
        token_pattern=r"[^ ]+",
    )
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_features=15000,
    )
    texts = [row.window for row in labeled]
    word.fit(texts)
    char.fit(texts)
    matrix = _matrix(word, char, labeled, _dense_matrix(labeled))
    model = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        solver="liblinear",
        max_iter=400,
    )
    model.fit(matrix, np.array([row.label for row in labeled]))
    return word, char, model


def _logreg_proba(word, char, model, rows: list[Row], dense: np.ndarray) -> np.ndarray:
    if not rows:
        return np.zeros(0)
    return model.predict_proba(_matrix(word, char, rows, dense))[:, 1]


def _matrix(word, char, rows: list[Row], dense: np.ndarray):
    texts = [row.window for row in rows]
    return sparse.hstack(
        [word.transform(texts), char.transform(texts), sparse.csr_matrix(dense)],
        format="csr",
    )


def _dense_matrix(rows: list[Row]) -> np.ndarray:
    if not rows:
        return np.zeros((0, 12))
    return np.array([row.dense for row in rows], dtype=np.float64)


def _fit_hgb(grouped, indices: list[int], scores: dict[int, np.ndarray]):
    rows: list[Row] = []
    used: list[float] = []
    for index in indices:
        for row, score in zip(grouped[index][1], scores[index]):
            if row.label is None:
                continue
            rows.append(row)
            used.append(float(score))
    return _fit_hgb_rows(rows, used)


def _fit_hgb_rows(rows: list[Row], scores: list[float] | np.ndarray):
    if len(scores) != len(rows):
        raise RuntimeError("длина оценок не совпала с фрагментами")
    labeled_x = []
    labeled_y = []
    weights = []
    y = np.array([row.label for row in rows])
    pos = max(int(y.sum()), 1)
    neg = max(len(y) - int(y.sum()), 1)
    for row, score in zip(rows, scores):
        labeled_x.append([*row.dense, float(score)])
        labeled_y.append(row.label)
        weights.append(len(y) / (2 * pos) if row.label == 1 else len(y) / (2 * neg))
    model = HistGradientBoostingClassifier(
        max_depth=4,
        max_iter=80,
        learning_rate=0.1,
        min_samples_leaf=20,
        random_state=0,
    )
    model.fit(np.array(labeled_x), np.array(labeled_y), sample_weight=np.array(weights))
    return model


def _hgb_proba(model, rows: list[Row], logreg_scores: np.ndarray) -> np.ndarray:
    if not rows:
        return np.zeros(0)
    matrix = np.column_stack([_dense_matrix(rows), logreg_scores])
    return model.predict_proba(matrix)[:, 1]


def _best_threshold(grouped, score_rows: list[np.ndarray | None]) -> tuple[float, float]:
    best_threshold = 0.5
    best_macro = -1.0
    for step in range(2, 99, 2):
        threshold = step / 100
        built = []
        for index, (chat, candidates) in enumerate(grouped):
            scores = score_rows[index]
            assert scores is not None and len(scores) == len(candidates)
            items = [
                (row.value, row.message_index, row.start, row.surface, float(score))
                for row, score in zip(candidates, scores)
            ]
            built.append((chat.vertical, chat.target or "", decide(items, threshold)))
        score = macro_f1(built).macro_f1
        if score > best_macro:
            best_macro = score
            best_threshold = threshold
    return best_threshold, best_macro


def _print_val(path: str) -> None:
    chats = load_chats(path)
    built = [(chat.vertical, chat.target or "", choose_classified(chat)) for chat in chats]
    _print_score(built)


def _print_val_model(path: str, model: dict, words: bool) -> None:
    chats = load_chats(path)
    built = []
    for chat in chats:
        rows = candidate_rows(chat, words=words)
        if not rows:
            pred = NONE
        else:
            probs = _score(model, rows)
            items = [
                (row.value, row.message_index, row.start, row.surface, float(prob))
                for row, prob in zip(rows, probs)
            ]
            pred = decide(items, model["threshold"])
        built.append((chat.vertical, chat.target or "", pred))
    _print_score(built)


def _print_score(built: list[tuple[str, str, str]]) -> None:
    score = macro_f1(built)
    print(f"val macro {score.macro_f1:.3f}", flush=True)
    for name in VERTICALS:
        item = score.by_vertical[name]
        print(f"  {name} {item.f1:.3f} C={item.c} P={item.p} T={item.t}", flush=True)


def _score(model: dict, rows: list[Row]) -> np.ndarray:
    dense = _dense_matrix(rows)
    proba = _logreg_proba(model["word"], model["char"], model["logreg"], rows, dense)
    if model["kind"] == "logreg":
        return proba
    return _hgb_proba(model["hgb"], rows, proba)


def _dense(
    chat: Chat,
    text: str,
    span: Span,
    surface: str,
    value: float,
    earlier: set[int],
) -> tuple[float, ...]:
    clause_start, clause_end = _clause_bounds(text, span.start, span.end)
    before = text[clause_start:span.start]
    after = text[span.end:clause_end]
    has_unit = bool(_MILLION.search(span.text) or _THOUSAND.search(surface) or _THOUSAND.search(span.text))
    if word_value(span.text) is not None:
        has_unit = word_has_unit(span.text)
    has_offer = bool(_OFFER.search(before) or _OFFER_AFTER.search(after))
    has_refusal = bool(_REFUSAL.search(f"{before} {after}"))
    echo = 1.0 if round(value) in earlier else 0.0
    vertical = tuple(1.0 if chat.vertical == name else 0.0 for name in VERTICALS)
    position = span.message_index / max(len(chat.messages) - 1, 1)
    letters = _leftover_letters(text, span)
    return (
        1.0 if has_unit else 0.0,
        1.0 if has_offer else 0.0,
        1.0 if has_refusal else 0.0,
        echo,
        *vertical,
        position,
        math.log1p(max(value, 0.0)),
        math.log1p(letters),
        span.start / max(len(text), 1),
    )


def _window(text: str, span: Span) -> str:
    left = _WORD.findall(text[max(0, span.start - 80) : span.start])[-4:]
    right = _WORD.findall(text[span.end : span.end + 80])[:4]
    parts = [f"L_{word.lower()}" for word in left]
    parts += [f"R_{word.lower()}" for word in right]
    return " ".join(parts)


def _clause_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    left = 0
    right = len(text)
    for match in _CLAUSE.finditer(text):
        if match.end() <= start:
            left = match.end()
        elif match.start() >= end and match.start() < right:
            right = match.start()
    return left, right


def _leftover_letters(text: str, span: Span) -> int:
    rest = _FILLER.sub(" ", text[: span.start] + text[span.end :])
    return len(re.sub(r"[^0-9A-Za-zА-Яа-яЁё]+", "", rest))


def _message_values(text: str, index: int, words: bool = False) -> set[int]:
    values: set[int] = set()
    spans = find_spans(text, message_index=index)
    if words:
        spans = merge_spans(spans, word_spans(text, message_index=index))
    for span in spans:
        value = to_number(span.text)
        if value is not None:
            values.add(round(value))
    return values


def _same_number(left: float, right: float) -> bool:
    return abs(left - right) <= max(1e-6, 1e-6 * abs(right))


if __name__ == "__main__":
    main()
