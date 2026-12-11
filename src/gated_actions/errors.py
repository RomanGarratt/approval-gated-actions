"""Refusal codes and the exceptions that carry them.

Every way the gate can say no has a stable, machine readable code. The eval harness and the
audit log both use these codes, so a refusal is always explainable after the fact.
"""

from __future__ import annotations

from enum import StrEnum


class RefusalCode(StrEnum):
    """Why the gate refused. Values are stable and appear in the audit log and eval files."""

    # Input from the person
    INPUT_EMPTY = "input_empty"
    INPUT_TOO_LONG = "input_too_long"

    # The model and its output
    MODEL_UNAVAILABLE = "model_unavailable"
    OUTPUT_TOO_LONG = "output_too_long"
    MALFORMED_OUTPUT = "malformed_output"
    UNKNOWN_ACTION = "unknown_action"
    SCHEMA_VIOLATION = "schema_violation"
    NO_ACTION = "no_action"

    # Approval
    TOO_MANY_PENDING = "too_many_pending"
    UNKNOWN_REQUEST = "unknown_request"
    TOKEN_INVALID = "token_invalid"
    TOKEN_EXPIRED = "token_expired"
    TOKEN_REPLAYED = "token_replayed"
    SESSION_MISMATCH = "session_mismatch"
    DENIED_BY_HUMAN = "denied_by_human"

    # Execution
    HANDLER_FAILED = "handler_failed"
    AUDIT_UNAVAILABLE = "audit_unavailable"


class GateError(Exception):
    """Base class for errors raised inside the package."""


class Refused(GateError):
    """Raised internally when a step must stop. The gate turns it into a ``Refusal`` value."""

    def __init__(self, code: RefusalCode, detail: str = "") -> None:
        super().__init__(f"{code.value}: {detail}" if detail else code.value)
        self.code = code
        self.detail = detail


class ModelUnavailable(GateError):
    """The model could not be reached or did not answer in time."""


class AuditIntegrityError(GateError):
    """The audit log on disk does not verify, so the gate will not append to it."""


class RegistryError(GateError):
    """An action or parameter definition is invalid. Raised at definition time, never at runtime."""
