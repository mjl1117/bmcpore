"""Append-only CSV checkpoint so a killed long run resumes without redoing rows."""
from __future__ import annotations

import csv
import io
import os
from pathlib import Path
from typing import Any, Iterator


# csv.Error text for a quoted field still open at EOF (strict mode); every other csv.Error is treated as single-record.
_END_OF_DATA = "unexpected end of data"


class CheckpointError(ValueError):
    """A checkpoint file has a malformed header or row.

    The message names the file and the line number (for a multi-line quoted
    row, the line on which the row ends). Subclasses ``ValueError``.
    """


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

    The header is written once, when the first row is appended. Each row is
    written, flushed and fsynced in a single call, so a kill mid-write leaves
    at most a final line with no trailing newline. Such an unterminated tail
    is ignored on read and cut off before the next append.

    Everything else is validated strictly. On read, every newline-terminated
    record, wherever it sits, must match the header and be validly quoted;
    otherwise ``CheckpointError`` names the file and line. That includes a
    kill that lands after a newline inside a quoted field: the open quote
    swallows the rest of the file, the tail cannot be told apart from
    corruption, and the file needs a manual repair (the error gives the line
    where the quote opened). ``append`` loads and validates the file on first
    use, raises the same errors, and leaves a malformed file untouched.
    Not safe for concurrent writers.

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
        """Parse and validate the file; return body records (header excluded).

        Only newline-terminated text is considered, so a final line cut short
        by a kill is ignored (and removed by the next ``append``). Every
        complete record, wherever it sits, must match the header's field count
        and be validly quoted; otherwise ``CheckpointError`` names the file and
        line. A kill inside a quoted field that contains a newline is reported
        the same way rather than guessed at: repair the file by hand.
        """
        text, _ = self._complete_text()
        reader = csv.reader(io.StringIO(text, newline=""), strict=True)
        records: list[list[str]] = []
        while True:
            start = reader.line_num + 1  # first line of the record about to be read
            try:
                rec = next(reader)
            except StopIteration:
                break
            except csv.Error as exc:
                if _END_OF_DATA in str(exc):
                    # An open quote swallows everything to EOF, so the tail cannot be
                    # told apart from corruption: only here is "delete from N" true.
                    raise CheckpointError(
                        f"{self.path}: line {reader.line_num}: invalid CSV ({exc}); the record starting at line "
                        f"{start} has an unterminated quote that swallowed everything after it. Repair by fixing "
                        f"or deleting line {start} and all lines after it, then resume."
                    ) from exc
                # Any other csv error (e.g. a stray quote) is local to one record; later rows are intact.
                raise CheckpointError(
                    f"{self.path}: line {reader.line_num}: invalid CSV ({exc}) in the record starting at line "
                    f"{start}. Later rows are not affected: repair that line alone, then resume."
                ) from exc
            if not records:
                if rec != self.fieldnames:
                    raise CheckpointError(
                        f"{self.path}: line {reader.line_num}: header {rec!r} does not match fieldnames {self.fieldnames!r}"
                    )
            elif len(rec) != len(self.fieldnames):
                raise CheckpointError(
                    f"{self.path}: line {reader.line_num}: malformed row has {len(rec)} fields, "
                    f"expected {len(self.fieldnames)}: {rec!r}"
                )
            records.append(rec)
        return records[1:]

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
        """Durably append ``row``; raise ``ValueError`` on a duplicate key or a row not matching fieldnames, and ``CheckpointError`` if the existing file is malformed."""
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
