"""Графики метрик на val. Пишет report/f1.png и report/outcomes.png."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt

from buyer_price.load import load_chats
from buyer_price.metric import NONE, VERTICALS, macro_f1
from buyer_price.classify import choose_classified
from buyer_price.select import APPROACHES, choose_answer

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"

EXACT = "#2a6f4e"
WRONG = "#c47b2b"
MISS = "#3d5a80"
EXTRA = "#9b3d4a"
INK = "#1c1c1c"
MUTED = "#5c5852"
PAPER = "#f6f4ef"


def collect(path: Path) -> tuple[dict[str, float], dict[str, Counter[str]]]:
    chats = load_chats(path)
    rows = []
    kinds = {name: Counter() for name in VERTICALS}
    for chat in chats:
        pred = choose_answer(chat)
        gold = chat.target or ""
        rows.append((chat.vertical, gold, pred))
        if gold == NONE and pred == NONE:
            kind = "both_none"
        elif gold == pred:
            kind = "exact"
        elif gold == NONE:
            kind = "extra"
        elif pred == NONE:
            kind = "miss"
        else:
            kind = "wrong"
        kinds[chat.vertical][kind] += 1
    score = macro_f1(rows)
    f1 = {name: score.by_vertical[name].f1 for name in VERTICALS}
    f1["macro"] = score.macro_f1
    return f1, kinds


def plot_f1(f1: dict[str, float], destination: Path) -> None:
    names = list(VERTICALS)
    values = [f1[name] for name in names]
    colors = [EXTRA if name == "Services" else EXACT for name in names]
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=140)
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    bars = ax.barh(names[::-1], values[::-1], color=colors[::-1], height=0.62)
    ax.axvline(f1["macro"], color=EXTRA, linestyle="--", linewidth=1)
    ax.set_xlim(0, 1)
    ax.set_xlabel("")
    ax.tick_params(colors=INK, labelsize=11)
    for spine in ax.spines.values():
        spine.set_color("#d9d3c7")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, value in zip(bars, values[::-1]):
        ax.text(
            min(value + 0.02, 0.97),
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
            ha="left",
            color=INK,
            fontsize=10,
        )
    ax.set_title(f"F1 на val, макро {f1['macro']:.3f}", loc="left", color=INK, fontsize=14)
    fig.tight_layout()
    fig.savefig(destination, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_outcomes(kinds: dict[str, Counter[str]], destination: Path) -> None:
    names = list(VERTICALS)
    keys = ("exact", "wrong", "miss", "extra")
    colors = (EXACT, WRONG, MISS, EXTRA)
    labels = ("точное совпадение", "другой текст", "пропуск", "лишняя цена")
    totals = [sum(kinds[name][key] for key in keys) for name in names]
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=140)
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    left = [0.0] * len(names)
    for key, color, label in zip(keys, colors, labels):
        shares = [
            (kinds[name][key] / total * 100 if total else 0)
            for name, total in zip(names, totals)
        ]
        ax.barh(names[::-1], shares[::-1], left=left[::-1], color=color, height=0.62, label=label)
        left = [acc + share for acc, share in zip(left, shares)]
    ax.set_xlim(0, 100)
    ax.tick_params(colors=INK, labelsize=11)
    for spine in ax.spines.values():
        spine.set_color("#d9d3c7")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        frameon=False,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        labelcolor=INK,
        fontsize=9,
    )
    ax.set_title("Состав ответа на val", loc="left", color=INK, fontsize=14)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)
    fig.savefig(destination, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_approaches(series: list[tuple[str, dict[str, float]]], destination: Path) -> None:
    colors = (
        "#d5ddd0",
        "#8faf96",
        EXACT,
        "#c4a574",
        "#3d5a80",
        "#9b3d4a",
        "#6d5a8a",
        "#16382c",
        "#c46b2c",
        "#1f6f6a",
    )
    count = len(series)
    fig, ax = plt.subplots(figsize=(max(8.0, 1.15 * count), 6.6), dpi=140)
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    names = list(VERTICALS)
    width = 0.8 / count
    positions = list(range(len(names)))
    for index, (label, scores) in enumerate(series):
        offset = (index - (count - 1) / 2) * width
        values = [scores[name] for name in names]
        ax.bar(
            [pos + offset for pos in positions],
            values,
            width=width * 0.92,
            color=colors[index % len(colors)],
            label=f"{label} {scores['macro']:.3f}",
        )
    ax.set_xticks(positions, names)
    ax.set_ylim(0, 1)
    ax.tick_params(colors=INK, labelsize=11)
    for spine in ax.spines.values():
        spine.set_color("#d9d3c7")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        frameon=False,
        labelcolor=INK,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
    )
    ax.set_title("Макро-F1 по способам на val", loc="left", color=INK, fontsize=14)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.42)
    fig.savefig(destination, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    REPORT.mkdir(exist_ok=True)
    chats = load_chats(ROOT / "data" / "val.csv")
    series = []
    approaches = (*APPROACHES, ("классификатор", choose_classified))
    for label, chooser in approaches:
        rows = [(chat.vertical, chat.target, chooser(chat)) for chat in chats]
        score = macro_f1(rows)
        scores = {name: score.by_vertical[name].f1 for name in VERTICALS}
        scores["macro"] = score.macro_f1
        series.append((label, scores))
        print(label, f"macro {score.macro_f1:.3f}")
    # Один просмотр val в Colab. Второй раз энкодер по val не гонять.
    series.append(
        (
            "энкодер",
            {
                "Goods": 0.863,
                "Transport": 0.893,
                "Realty": 0.808,
                "Services": 0.565,
                "macro": 0.782,
            },
        )
    )
    print("энкодер macro 0.782")
    # Один просмотр val у классификатора со словами. Второй раз не гонять.
    series.append(
        (
            "словами",
            {
                "Goods": 0.870,
                "Transport": 0.896,
                "Realty": 0.820,
                "Services": 0.547,
                "macro": 0.783,
            },
        )
    )
    print("словами macro 0.783")
    plot_approaches(series, REPORT / "approaches.png")
    f1, kinds = collect(ROOT / "data" / "val.csv")
    plot_f1(f1, REPORT / "f1.png")
    plot_outcomes(kinds, REPORT / "outcomes.png")
    print(f"macro {f1['macro']:.3f}")
    for name in VERTICALS:
        bucket = kinds[name]
        print(
            name,
            f"f1 {f1[name]:.3f}",
            "exact", bucket["exact"],
            "wrong", bucket["wrong"],
            "miss", bucket["miss"],
            "extra", bucket["extra"],
        )
    print(REPORT / "f1.png")
    print(REPORT / "outcomes.png")


if __name__ == "__main__":
    main()
