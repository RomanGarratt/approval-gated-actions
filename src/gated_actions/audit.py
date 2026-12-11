"""Append only, hash chained audit log.

Each line is one JSON object::

    {"seq": 3, "ts": "2026-01-01T00:00:00Z", "event": "executed", "data": {...},
     "prev": "<hash of entry 2>", "hash": "<sha256 of this entry without 'hash'>"}

Changing, removing or reordering any entry breaks the chain from that point on, and ``verify``
reports the first entry that does not check out. Two limits are worth stating plainly:

* Cutting entries off the *end* leaves a shorter chain that still verifies. Record ``head()``
  somewhere the log's writer cannot change (a ticket, another machine, a signed commit) and pass
  it to ``verify(expect_head=...)`` to catch that.
* Anyone who can rewrite the whole file can also recompute every hash. A hash chain proves the
  log is internally consistent, not who wrote it. Signing entries or shipping them off the
  machine is the next step for a deployment that needs that.

What goes in: event names, action ids, refusal codes, session ids, counts and digests. What never
goes in: the person's words, model output, parameter values or approval tokens.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import AuditIntegrityError
from .registry import canonical_json

GENESIS = "0" * 64
EVENTS = (
    "suggested",
    "refused",
    "approval_issued",
    "approval_refused",
    "denied",
    "approved",
    "executed",
    "execution_failed",
)
_MAX_STR = 200


def _utc(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def entry_hash(entry: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical JSON of an entry, ignoring any existing ``hash`` field."""
    body = {k: v for k, v in entry.items() if k != "hash"}
    return hashlib.sha256(canonical_json(body).encode("ascii")).hexdigest()


def _clean(data: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in data.items():
        if isinstance(value, bool | int | float) or value is None:
            out[str(key)[:64]] = value
        elif isinstance(value, list | tuple):
            out[str(key)[:64]] = [str(v)[:_MAX_STR] for v in value][:20]
        else:
            out[str(key)[:64]] = str(value)[:_MAX_STR]
    return out


@dataclass(frozen=True)
class VerifyResult:
    """The outcome of ``verify``. ``bad_line`` is 1 based and ``None`` when the log is fine."""

    ok: bool
    entries: int
    head: str
    bad_line: int | None = None
    reason: str = ""


def verify_lines(lines: Iterable[str], expect_head: str | None = None) -> VerifyResult:
    """Check a sequence of log lines. Blank lines are not allowed: the writer never makes them."""
    prev = GENESIS
    count = 0
    for number, line in enumerate(lines, start=1):
        try:
            entry = json.loads(line)
        except ValueError:
            return VerifyResult(False, count, prev, number, "not valid JSON")
        if not isinstance(entry, dict):
            return VerifyResult(False, count, prev, number, "not a JSON object")
        if set(entry) != {"seq", "ts", "event", "data", "prev", "hash"}:
            return VerifyResult(False, count, prev, number, "unexpected or missing fields")
        if entry["seq"] != count:
            return VerifyResult(
                False, count, prev, number, f"sequence is {entry['seq']!r}, expected {count}"
            )
        if entry["prev"] != prev:
            return VerifyResult(False, count, prev, number, "does not link to the entry before it")
        if entry["event"] not in EVENTS:
            return VerifyResult(False, count, prev, number, f"unknown event {entry['event']!r}")
        if entry_hash(entry) != entry["hash"]:
            return VerifyResult(False, count, prev, number, "hash does not match the contents")
        prev = entry["hash"]
        count += 1
    if expect_head is not None and expect_head != prev:
        return VerifyResult(
            False,
            count,
            prev,
            None,
            "head does not match the expected value (entries removed or added)",
        )
    return VerifyResult(True, count, prev)


class AuditLog:
    """A hash chained log, in memory or backed by a file opened in append mode.

    Opening an existing file verifies it first. A log that does not verify is refused with
    ``AuditIntegrityError`` rather than extended, so a tampered history is never silently papered
    over by new, valid looking entries.
    """

    def __init__(
        self, path: str | os.PathLike[str] | None = None, clock: Callable[[], float] = time.time
    ) -> None:
        self.path = Path(path) if path is not None else None
        self._clock = clock
        self._lock = threading.Lock()
        self._memory: list[str] = []
        self._seq = 0
        self._head = GENESIS
        if self.path is not None and self.path.exists():
            result = verify_lines(self._read_lines())
            if not result.ok:
                raise AuditIntegrityError(
                    f"{self.path.name} fails verification at line {result.bad_line}: "
                    f"{result.reason}"
                )
            self._seq, self._head = result.entries, result.head

    def _read_lines(self) -> list[str]:
        if self.path is None:
            return list(self._memory)
        with self.path.open("r", encoding="utf-8") as fh:
            return fh.read().splitlines()

    def append(self, event: str, **data: Any) -> dict[str, Any]:
        """Write one entry and return it. Raises ``OSError`` if the file cannot be written."""
        if event not in EVENTS:
            raise ValueError(f"unknown audit event {event!r}")
        with self._lock:
            entry: dict[str, Any] = {
                "seq": self._seq,
                "ts": _utc(self._clock()),
                "event": event,
                "data": _clean(data),
                "prev": self._head,
            }
            entry["hash"] = entry_hash(entry)
            line = json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            if self.path is None:
                self._memory.append(line)
            else:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
            self._seq += 1
            self._head = entry["hash"]
            return entry

    def entries(self) -> list[dict[str, Any]]:
        """All entries, oldest first."""
        with self._lock:
            return [json.loads(line) for line in self._read_lines()]

    def head(self) -> str:
        """The hash of the newest entry. Store it elsewhere to detect truncation later."""
        with self._lock:
            return self._head

    def verify(self, expect_head: str | None = None) -> VerifyResult:
        with self._lock:
            return verify_lines(self._read_lines(), expect_head)


def verify_file(path: str | os.PathLike[str], expect_head: str | None = None) -> VerifyResult:
    """Verify a log file on disk without opening it for writing."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return verify_lines(fh.read().splitlines(), expect_head)
