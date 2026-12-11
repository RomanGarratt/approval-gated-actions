"""Approval gated actions for LLM assistants.

A model may only *suggest* an action from an allowlist. The suggestion is validated against a
schema, waits for a single use, session bound, time limited approval from a person, and every step
is written to a hash chained audit log. Anything else is refused.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .approvals import ApprovalBroker, Grant, PendingApproval
from .audit import AuditLog, VerifyResult, verify_file
from .errors import RefusalCode
from .gate import Execution, Gate, Proposal, Refusal
from .model import FakeModel, Model, ModelRequest, OllamaModel, ScriptedModel
from .registry import Action, Registry, Risk, boolean, choice, integer, string
from .router import Router, Suggestion

__all__ = [
    "Action",
    "ApprovalBroker",
    "AuditLog",
    "Execution",
    "FakeModel",
    "Gate",
    "Grant",
    "Model",
    "ModelRequest",
    "OllamaModel",
    "PendingApproval",
    "Proposal",
    "Refusal",
    "RefusalCode",
    "Registry",
    "Risk",
    "Router",
    "ScriptedModel",
    "Suggestion",
    "VerifyResult",
    "__version__",
    "boolean",
    "choice",
    "integer",
    "string",
    "verify_file",
]
