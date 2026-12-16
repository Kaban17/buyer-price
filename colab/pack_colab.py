"""Архив для Colab: код и train/val. test и веса не входят, в git архив не класть."""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = Path(__file__).resolve().parent / "buyer-price-colab.zip"
PREFIX = "buyer-price"


def main() -> None:
    train = ROOT / "data" / "train.csv"
    val = ROOT / "data" / "val.csv"
    missing = [path for path in (train, val) if not path.is_file()]
    if missing:
        raise SystemExit("нет " + ", ".join(str(path) for path in missing))
    sources = [
        path
        for path in (ROOT / "buyer_price").glob("*.py")
        if path.is_file()
    ]
    sources.extend(
        [
            ROOT / "requirements.txt",
            ROOT / "requirements-dev.txt",
            ROOT / "README.md",
            ROOT / "colab" / "train_encoder.ipynb",
            ROOT / "colab" / "pack_colab.py",
            train,
            val,
        ]
    )
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(DEST, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sources:
            archive.write(path, f"{PREFIX}/{path.relative_to(ROOT).as_posix()}")
    names = zipfile.ZipFile(DEST).namelist()
    if any(name.endswith("test.csv") for name in names):
        DEST.unlink()
        raise SystemExit("в архив попал test.csv")
    print(f"{DEST} {DEST.stat().st_size} bytes, files {len(names)}")


if __name__ == "__main__":
    main()
