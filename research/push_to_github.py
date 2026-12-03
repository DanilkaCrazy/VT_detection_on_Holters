"""Copy the project into a fresh clone of the target GitHub repository.

Generated artefacts (large .npy/.pt files and the 54 MB corpus) are excluded:
they are reproducible with the scripts in research/.
"""

from __future__ import annotations

import shutil
from pathlib import Path

SOURCE = Path(
    r"D:\ИТМО\Разработка нейросетевого алгоритма детекции и классификации нарушений ритма сердца"
    r"\ECG_detection_1\detection_class_vt_on_holter"
)
TARGET = Path(r"C:\Users\User\AppData\Local\Temp\opencode\vt_clone_check")

IGNORE_NAMES = {"__pycache__", ".pytest_cache", ".git", "catboost_info"}
IGNORE_SUFFIXES = {".npy", ".pt", ".pth", ".ckpt"}
IGNORE_EXACT = {
    "unified_vt_corpus.jsonl",
    "pseudo_windows.jsonl",
    "approved_windows.jsonl",
}


def ignore(directory: str, names: list[str]) -> set[str]:
    skipped = set()
    for name in names:
        path = Path(directory) / name
        if name in IGNORE_NAMES or path.suffix in IGNORE_SUFFIXES or name in IGNORE_EXACT:
            skipped.add(name)
    return skipped


def main() -> None:
    if not (TARGET / ".git").exists():
        raise SystemExit(f"Not a git clone: {TARGET}")
    for item in SOURCE.iterdir():
        if item.name in IGNORE_NAMES:
            continue
        destination = TARGET / item.name
        if item.is_dir():
            if destination.exists():
                shutil.rmtree(destination)
            shutil.copytree(item, destination, ignore=ignore)
        else:
            if item.suffix in IGNORE_SUFFIXES or item.name in IGNORE_EXACT:
                continue
            shutil.copy2(item, destination)
    print("copied:", sum(1 for _ in TARGET.rglob("*") if _.is_file()), "files")


if __name__ == "__main__":
    main()
