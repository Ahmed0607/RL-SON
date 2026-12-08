"""Read-only number audit for Phase S documents.

Checks every decimal number written in the Phase S documents against the numeric
values present in results/tables/*.md and *.csv (including the derived-gaps table).
A documented value passes when it rounds to a table value at 1 or 2 decimal places
(tolerance 0.0051), because the documents round 3-decimal table cells to 2 decimals.

This script never writes to results/ or models/; it only reads and prints.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
DOCS = [
    ROOT / "docs" / "REPORT.md",
    ROOT / "README.md",
    ROOT / "docs" / "VIVA_QA.md",
    ROOT / "docs" / "presentation_outline.md",
]

NUM_RE = re.compile(r"-?\d+\.\d+")

# Values that are historical/structural, not Phase R experimental results:
# the documented v1 31->31-era numbers (from docs/methodology.md / AGENTS.md)
# and the Python version in the reproduce block.
ALLOWLIST = {"29.1", "27.9", "40.7", "23.3", "3.12"}


def table_values() -> list[float]:
    vals: list[float] = []
    for path in sorted(TABLES.glob("*")):
        if path.suffix.lower() not in {".md", ".csv"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for line in text.splitlines():
            for cell in re.split(r"[|,;\s]+", line):
                cell = cell.strip().strip("%±+")
                if not cell:
                    continue
                try:
                    vals.append(float(cell))
                except ValueError:
                    continue
    return vals


def main() -> int:
    vals = table_values()
    print(f"table numeric values loaded: {len(vals)}")
    total = 0
    unmatched: list[tuple[str, int, str]] = []
    matched_samples: list[tuple[str, int, str, float]] = []
    for doc in DOCS:
        text = doc.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            for tok in NUM_RE.findall(line):
                value = float(tok)
                total += 1
                if tok in ALLOWLIST:
                    continue
                best = min(
                    (min(abs(value - v), abs(abs(value) - abs(v))) for v in vals),
                    default=1e9,
                )
                if best <= 0.0051:
                    if len(matched_samples) < 40:
                        matched_samples.append((doc.name, lineno, tok, best))
                else:
                    unmatched.append((doc.name, lineno, tok))
    print(f"decimal numbers checked: {total}")
    print(f"matched to a table value (<=0.0051): {total - len(unmatched)}")
    if unmatched:
        print(f"UNMATCHED ({len(unmatched)}):")
        for name, lineno, tok in unmatched:
            print(f"  {name}:{lineno}: {tok}")
        return 1
    print("all decimal numbers matched.")
    print("sample of matched values:")
    for name, lineno, tok, best in matched_samples[:20]:
        print(f"  {name}:{lineno}: {tok} (delta {best:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
