"""Append-only CSV checkpoint so a killed long run resumes without redoing rows."""
from __future__ import annotations

import csv
import io
import os
from pathlib import Path
from typing import Any, Iterator


def _coerce(value: Any) -> int | str:
    """Return ``int(value)`` when it parses as an integer, else ``str(value)``.

    CSV stores ``37`` as ``"37"``; coercing on read and on append keeps keys
    comparable so resume does not silently re-run finished work.
    """
    text = str(value)
    try:
        return int(text)
    except ValueError:
        return text


class RowCheckpoint:
    """Resumable, append-only CSV of result rows identified by key fields.

    The header is written once. Each row is written and fsynced in a single
    call, so a kill leaves at most one partial final line; that line is
    ignored on read and cut off before the next append. Not safe for
    concurrent writers.

    Key values are compared after coercion (integer-looking text becomes
    ``int``), so key fields should not hold strings such as ``"007"`` that
    differ from their integer form.
    """

    def __init__(self, path: Path, key_fields: tuple[str, ...], fieldnames: list[str]) -> None:
        """Bind to ``path`` without touching disk."""
        missing = [k for k in key_fields if k not in fieldnames]
        if not key_fields or missing:
            raise ValueError(f"key_fields {key_fields!r} must be non-empty and within fieldnames (missing: {missing})")
        self.path = Path(path)
        self.key_fields = tuple(key_fields)
        self.fieldnames = list(fieldnames)
        self._keys: set[tuple] | None = None

    def _complete_text(self) -> tuple[str, int]:
        """Return (text up to the last newline, byte length of that text)."""
        if not self.path.exists():
            return "", 0
        raw = self.path.read_bytes()
        cut = raw.rfind(b"\n") + 1
        return raw[:cut].decode("utf-8"), cut

    def _records(self) -> list[list[str]]:
        """Parse trusted records (header excluded); verify header; drop short rows."""
        text, _ = self._complete_text()
        records = list(csv.reader(io.StringIO(text, newline="")))
        if not records:
            return []
        if records[0] != self.fieldnames:
            raise ValueError(f"{self.path}: header {records[0]!r} does not match fieldnames {self.fieldnames!r}")
        body = records[1:]
        if body and len(body[-1]) != len(self.fieldnames):
            body.pop()
        return body

    def _key_of(self, row: dict) -> tuple:
        return tuple(_coerce(row[k]) for k in self.key_fields)

    def rows(self) -> Iterator[dict]:
        """Yield completed rows as dicts of strings, in file order."""
        for rec in self._records():
            yield dict(zip(self.fieldnames, rec))

    def done_keys(self) -> set[tuple]:
        """Return the set of key tuples already stored, with int-looking values as ``int``."""
        self._keys = {self._key_of(r) for r in self.rows()}
        return set(self._keys)

    def append(self, row: dict) -> None:
        """Durably append ``row``; raise ``ValueError`` on a duplicate key or malformed row."""
        if set(row) != set(self.fieldnames):
            raise ValueError(f"row fields {sorted(row)} do not match fieldnames {sorted(self.fieldnames)}")
        if self._keys is None:
            self.done_keys()
        key = self._key_of(row)
        if key in self._keys:  # type: ignore[operator]
            raise ValueError(f"duplicate key {key!r} already in {self.path}")
        text, length = self._complete_text()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=self.fieldnames, lineterminator="\n")
        if not text:
            writer.writeheader()
        writer.writerow(row)
        with open(self.path, "ab") as fh:
            fh.truncate(length)  # drop any partial tail left by a kill
            fh.seek(length)
            fh.write(buf.getvalue().encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
        self._keys.add(key)  # type: ignore[union-attr]
