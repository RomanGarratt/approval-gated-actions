"""Turn raw model output into a validated suggestion, or refuse.

The model's text is treated as untrusted data from start to finish. It is never evaluated, never
passed to a shell and never used to pick a code path except by exact lookup in the registry. The
parser is strict on purpose:

* the whole output must be exactly one JSON object, with nothing before or after it;
* duplicate keys are refused (``json.loads`` would silently keep the last one, which is a classic
  way to smuggle a second value past a reviewer who reads the first);
* ``NaN`` and ``Infinity`` are refused;
* only the keys ``action``, ``params`` and ``reason`` are allowed at the top level, so a model
  cannot add ``"approved": true`` or similar and hope something downstream reads it;
* the action id must be registered and the params must pass that action's schema.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .errors import RefusalCode, Refused
from .registry import Params, Registry

MAX_OUTPUT_CHARS = 4000
MAX_REASON_CHARS = 200
TOP_LEVEL_KEYS = frozenset({"action", "params", "reason"})
NO_ACTION = "none"


@dataclass(frozen=True)
class Suggestion:
    """A suggestion that passed every check. It still needs a human approval to run."""

    action_id: str
    params: Params
    reason: str


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise Refused(RefusalCode.MALFORMED_OUTPUT, f"duplicate key {key!r}")
        out[key] = value
    return out


def _no_constants(name: str) -> object:
    raise Refused(RefusalCode.MALFORMED_OUTPUT, f"{name} is not allowed")


def parse_output(raw: object) -> dict[str, Any]:
    """Parse the model's text into a dict, or raise ``Refused`` with a precise code."""
    if not isinstance(raw, str):
        raise Refused(RefusalCode.MALFORMED_OUTPUT, "model output was not text")
    if len(raw) > MAX_OUTPUT_CHARS:
        raise Refused(RefusalCode.OUTPUT_TOO_LONG, f"over {MAX_OUTPUT_CHARS} characters")
    text = raw.strip()
    if not text.startswith("{") or not text.endswith("}"):
        raise Refused(RefusalCode.MALFORMED_OUTPUT, "output must be a single JSON object")
    try:
        obj = json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_no_constants)
    except Refused:
        raise
    except (ValueError, RecursionError) as exc:
        raise Refused(RefusalCode.MALFORMED_OUTPUT, "output is not valid JSON") from exc
    if not isinstance(obj, dict):  # pragma: no cover (guarded by the brace check above)
        raise Refused(RefusalCode.MALFORMED_OUTPUT, "output must be a JSON object")
    return obj


class Router:
    """Validate model output against a registry."""

    def __init__(self, registry: Registry) -> None:
        self.registry = registry

    def route(self, raw: object) -> Suggestion:
        """Return a ``Suggestion`` or raise ``Refused``. Never returns anything unvalidated."""
        obj = parse_output(raw)

        extra = sorted(set(obj) - TOP_LEVEL_KEYS)
        if extra:
            raise Refused(
                RefusalCode.SCHEMA_VIOLATION, f"unexpected top level key(s): {', '.join(extra)}"
            )
        if "action" not in obj:
            raise Refused(RefusalCode.SCHEMA_VIOLATION, "missing 'action'")

        reason = obj.get("reason", "")
        if not isinstance(reason, str):
            raise Refused(RefusalCode.SCHEMA_VIOLATION, "'reason' must be a string")
        reason = re.sub(r"\s+", " ", reason).strip()[:MAX_REASON_CHARS]

        action_id = obj["action"]
        if action_id == NO_ACTION:
            raise Refused(RefusalCode.NO_ACTION, reason or "the model found no matching action")

        action = self.registry.get(action_id)
        if action is None:
            shown = action_id if isinstance(action_id, str) else type(action_id).__name__
            raise Refused(
                RefusalCode.UNKNOWN_ACTION, f"{str(shown)[:60]!r} is not on the allowlist"
            )

        params = action.validate(obj.get("params", {}))
        return Suggestion(action.id, params, reason)
