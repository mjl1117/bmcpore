"""Minimal FASTA reading and writing on ``(header, sequence)`` tuples.

Headers are kept whole (everything after ``>``) because the reference row is
later located by its ``|``-delimited accession field.
"""
from __future__ import annotations

import os
from pathlib import Path

Record = tuple[str, str]


def parse_fasta(text: str) -> list[Record]:
    """Parse FASTA text into ``(header, sequence)`` tuples.

    Wrapped sequence lines are joined; blank lines and ``;`` comment lines are
    skipped. Raises ``ValueError`` for sequence data before the first header and
    for a header with no sequence, since either would otherwise shift records.
    """
    records: list[Record] = []
    header: str | None = None
    parts: list[str] = []

    def flush() -> None:
        if header is None:
            return
        seq = "".join(parts)
        if not seq:
            raise ValueError(f"record {header!r} has no sequence")
        records.append((header, seq))

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith(">"):
            flush()
            header, parts = line[1:].strip(), []
        elif header is None:
            raise ValueError("sequence data before the first header line")
        else:
            parts.append("".join(line.split()))
    flush()
    return records


def read_fasta(path: Path | str) -> list[Record]:
    """Read a FASTA file with :func:`parse_fasta`."""
    return parse_fasta(Path(path).read_text(encoding="utf-8"))


def write_fasta(path: Path | str, records: list[Record], width: int = 80) -> Path:
    """Write ``records`` atomically (temp file, then rename) and return ``path``.

    A header containing a newline raises ``ValueError`` and leaves any existing
    file untouched.
    """
    path = Path(path)
    chunks: list[str] = []
    for header, seq in records:
        if "\n" in header or "\r" in header:
            raise ValueError(f"header contains a newline: {header!r}")
        chunks.append(f">{header}\n")
        chunks.extend(seq[i : i + width] + "\n" for i in range(0, len(seq), width))
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text("".join(chunks), encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path
