"""Read-only path check for Phase S documents.

Extracts backtick paths and Markdown link targets that start with a repo directory,
then checks that each exists. Globs, URLs and placeholders are ignored.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [ROOT / "README.md"] + sorted((ROOT / "docs").glob("*.md"))
PREFIXES = ("docs/", "results/", "src/", "scripts/", "tests/", "data/", "models/",
            "notebooks/", "archive/", "colab/", "AGENTS.md", "STATUS.md", "README.md",
            "requirements.txt", "pyproject.toml")
BACKTICK = re.compile(r"`([^`]+)`")
LINK = re.compile(r"\]\(([^)]+)\)")


def candidates(text: str):
    for rx in (BACKTICK, LINK):
        for raw in rx.findall(text):
            tok = raw.strip().strip("`'\"")
            tok = tok.split("#")[0].strip()
            if not tok or tok.startswith(("http://", "https://")):
                continue
            if any(ch in tok for ch in "*<> "):
                continue
            tok = tok.replace("\\", "/")
            if tok.startswith(PREFIXES):
                yield tok


def main() -> int:
    missing = []
    checked = 0
    seen = set()
    for doc in FILES:
        text = doc.read_text(encoding="utf-8")
        for tok in candidates(text):
            if (doc.name, tok) in seen:
                continue
            seen.add((doc.name, tok))
            checked += 1
            if not (ROOT / tok.rstrip("/")).exists():
                missing.append((doc.name, tok))
    print(f"paths checked: {checked}")
    if missing:
        print(f"MISSING ({len(missing)}):")
        for name, tok in missing:
            print(f"  {name}: {tok}")
        return 1
    print("all referenced paths exist.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
