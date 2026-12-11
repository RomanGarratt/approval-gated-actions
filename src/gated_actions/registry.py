"""The allowlist: which actions exist and exactly what parameters each one accepts.

An action that is not in the registry does not exist as far as the gate is concerned. Parameters
are checked against a small, strict schema: every key must be declared, every declared key that is
required must be present, and types are matched exactly (``True`` is not an integer here, ``1.0``
is not an integer, and strings may not carry control or invisible formatting characters).

The schema language is deliberately tiny. A larger language (full JSON Schema, say) would be more
expressive and also a larger attack surface. Four types cover the actions this pattern is meant
for: things a person would be comfortable approving from a one line summary.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from .errors import RefusalCode, Refused, RegistryError

_ID = re.compile(r"^[a-z][a-z0-9_]{1,47}$")
_PARAM = re.compile(r"^[a-z][a-z0-9_]{0,47}$")
MAX_PARAMS = 8

Params = dict[str, Any]
Handler = Callable[[Params], str]


class Risk(StrEnum):
    """How much an action can change. Shown to the person who approves it."""

    READ = "read"
    WRITE = "write"


@dataclass(frozen=True)
class Param:
    """One parameter. Build with the ``string``, ``integer``, ``boolean`` and ``choice`` helpers."""

    name: str
    kind: str
    required: bool = True
    max_length: int = 0
    pattern: str | None = None
    minimum: int | None = None
    maximum: int | None = None
    choices: tuple[str, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        if not _PARAM.fullmatch(self.name):
            raise RegistryError(f"parameter name must match {_PARAM.pattern}: {self.name!r}")
        if self.kind not in ("string", "integer", "boolean", "choice"):
            raise RegistryError(f"unknown parameter kind {self.kind!r}")
        if self.kind == "string" and not 0 < self.max_length <= 2000:
            raise RegistryError("string parameters need a max_length between 1 and 2000")
        if self.kind == "integer" and (self.minimum is None or self.maximum is None):
            raise RegistryError("integer parameters need both a minimum and a maximum")
        if self.kind == "choice" and not self.choices:
            raise RegistryError("choice parameters need at least one choice")
        if self.pattern is not None:
            re.compile(self.pattern)

    def check(self, value: object) -> object:
        """Return the value if it is acceptable, otherwise raise ``Refused``."""
        match self.kind:
            case "string":
                return self._check_string(value)
            case "integer":
                # bool is a subclass of int in Python; a model sending true for an id is refused.
                if type(value) is not int:
                    raise _schema(f"{self.name} must be an integer")
                assert self.minimum is not None
                assert self.maximum is not None
                if not self.minimum <= value <= self.maximum:
                    raise _schema(f"{self.name} must be between {self.minimum} and {self.maximum}")
                return value
            case "boolean":
                if type(value) is not bool:
                    raise _schema(f"{self.name} must be true or false")
                return value
            case _:
                if type(value) is not str or value not in self.choices:
                    raise _schema(f"{self.name} must be one of {', '.join(self.choices)}")
                return value

    def _check_string(self, value: object) -> str:
        if type(value) is not str:
            raise _schema(f"{self.name} must be a string")
        if not value.strip():
            raise _schema(f"{self.name} must not be empty")
        if len(value) > self.max_length:
            raise _schema(f"{self.name} is longer than {self.max_length} characters")
        for ch in value:
            # Cc: control characters (newlines included). Cf: invisible formatting such as
            # zero width spaces and bidirectional overrides, which can make an approval summary
            # read differently from what will actually run.
            if unicodedata.category(ch) in ("Cc", "Cf", "Co", "Cs"):
                raise _schema(f"{self.name} contains a control or invisible character")
        if self.pattern is not None and not re.fullmatch(self.pattern, value):
            raise _schema(f"{self.name} has an unexpected format")
        return value

    def describe(self) -> str:
        """A short human readable description, used in prompts and the CLI."""
        match self.kind:
            case "string":
                shape = f"string, up to {self.max_length} characters"
            case "integer":
                shape = f"integer from {self.minimum} to {self.maximum}"
            case "boolean":
                shape = "true or false"
            case _:
                shape = "one of " + ", ".join(self.choices)
        optional = "" if self.required else ", optional"
        extra = f". {self.description}" if self.description else ""
        return f"{self.name} ({shape}{optional}){extra}"


def string(
    name: str,
    *,
    max_length: int,
    pattern: str | None = None,
    required: bool = True,
    description: str = "",
) -> Param:
    """A string parameter. ``max_length`` is mandatory so nothing unbounded reaches a handler."""
    return Param(
        name, "string", required, max_length=max_length, pattern=pattern, description=description
    )


def integer(
    name: str, *, minimum: int, maximum: int, required: bool = True, description: str = ""
) -> Param:
    """An integer parameter with a mandatory inclusive range."""
    return Param(
        name, "integer", required, minimum=minimum, maximum=maximum, description=description
    )


def boolean(name: str, *, required: bool = True, description: str = "") -> Param:
    """A strict boolean parameter. Strings such as ``"true"`` are refused."""
    return Param(name, "boolean", required, description=description)


def choice(
    name: str, choices: Iterable[str], *, required: bool = True, description: str = ""
) -> Param:
    """A parameter that must be exactly one of a fixed set of strings."""
    return Param(name, "choice", required, choices=tuple(choices), description=description)


def _schema(detail: str) -> Refused:
    return Refused(RefusalCode.SCHEMA_VIOLATION, detail)


@dataclass(frozen=True)
class Action:
    """One allowlisted action: an id, a summary a person can approve, a schema and a handler."""

    id: str
    title: str
    risk: Risk
    handler: Handler = field(compare=False, repr=False)
    params: tuple[Param, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        if not _ID.fullmatch(self.id):
            raise RegistryError(f"action id must match {_ID.pattern}: {self.id!r}")
        if self.id == "none":
            raise RegistryError("'none' is reserved for the model to say no action fits")
        names = [p.name for p in self.params]
        if len(names) != len(set(names)):
            raise RegistryError(f"duplicate parameter names in {self.id}")
        if len(names) > MAX_PARAMS:
            raise RegistryError(f"{self.id} has more than {MAX_PARAMS} parameters")
        if not callable(self.handler):
            raise RegistryError(f"{self.id} needs a callable handler")

    def validate(self, params: object) -> Params:
        """Check params against the schema and return a clean copy, or raise ``Refused``."""
        if not isinstance(params, dict):
            raise _schema("params must be a JSON object")
        declared = {p.name: p for p in self.params}
        unknown = sorted(str(k) for k in params if k not in declared)
        if unknown:
            raise _schema(f"unexpected parameter(s) for {self.id}: {', '.join(unknown)}")
        clean: Params = {}
        for p in self.params:
            if p.name not in params:
                if p.required:
                    raise _schema(f"missing required parameter {p.name}")
                continue
            clean[p.name] = p.check(params[p.name])
        return clean

    def summary(self, params: Mapping[str, Any]) -> str:
        """The line a person reads before approving. Values use repr so quoting is visible."""
        if not params:
            return self.title
        shown = ", ".join(f"{k}={params[k]!r}" for k in sorted(params))
        return f"{self.title} ({shown})"


class Registry:
    """An immutable set of actions, looked up by id."""

    def __init__(self, actions: Iterable[Action]) -> None:
        by_id: dict[str, Action] = {}
        for a in actions:
            if a.id in by_id:
                raise RegistryError(f"duplicate action id {a.id}")
            by_id[a.id] = a
        if not by_id:
            raise RegistryError("a registry needs at least one action")
        self._by_id = by_id

    def get(self, action_id: object) -> Action | None:
        """Return the action, or ``None`` for anything that is not an exact, registered id."""
        if type(action_id) is not str:
            return None
        return self._by_id.get(action_id)

    def __contains__(self, action_id: object) -> bool:
        return self.get(action_id) is not None

    def __iter__(self) -> Iterator[Action]:
        return iter(self._by_id.values())

    def __len__(self) -> int:
        return len(self._by_id)

    def ids(self) -> tuple[str, ...]:
        return tuple(self._by_id)


def canonical_json(value: object) -> str:
    """Deterministic JSON: sorted keys, no whitespace, ASCII only. Used for hashing."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def action_digest(action_id: str, params: Mapping[str, Any]) -> str:
    """A SHA-256 over the action id and its validated params. An approval is bound to this value."""
    return hashlib.sha256(
        canonical_json({"action": action_id, "params": dict(params)}).encode("ascii")
    ).hexdigest()
