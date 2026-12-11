"""The gate: suggest, approve, execute, and write down every step.

``Gate.propose`` asks the model for a suggestion, validates it and opens an approval request.
``Gate.approve`` redeems the approval and runs the stored action exactly once. Both return either
a success value or a ``Refusal``; neither raises for an expected "no". Every outcome, success or
refusal, is appended to the audit log before the call returns.

Fail closed rules:

* If the model is unreachable, the answer is a refusal, not a fallback guess.
* If the audit log cannot be written before an action runs, the action does not run.
* The params are validated twice: once when the model suggests them and again just before the
  handler runs, against the registry as it is at that moment.
"""

from __future__ import annotations

import hashlib
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

from .approvals import ApprovalBroker, PendingApproval
from .audit import AuditLog
from .errors import ModelUnavailable, RefusalCode, Refused
from .model import Model, ModelRequest, build_system_prompt
from .registry import Registry, action_digest
from .router import Router, Suggestion

MAX_INPUT_CHARS = 2000
MAX_HANDLER_OUTPUT = 4000


@dataclass(frozen=True)
class Refusal:
    """A "no", with a stable code and a short human readable detail."""

    code: RefusalCode
    detail: str = ""
    ok: bool = False

    def __str__(self) -> str:
        return f"refused ({self.code.value}): {self.detail}" if self.detail else self.code.value


@dataclass(frozen=True)
class Proposal:
    """A validated suggestion waiting for a person.

    Show ``summary`` to the person and give ``approval.token`` to them only, never to the model.
    """

    suggestion: Suggestion
    approval: PendingApproval
    ok: bool = True

    @property
    def summary(self) -> str:
        return self.approval.summary


@dataclass(frozen=True)
class Execution:
    """An action that ran. ``output`` is the handler's text, cut to a fixed size."""

    action_id: str
    output: str
    truncated: bool
    ok: bool = True


def _session_tag(session_id: str) -> str:
    """Session ids are logged as a short hash so the log does not double as a session store."""
    return hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:12]


class Gate:
    """Glue between the model, the router, the approval broker, the handlers and the audit log."""

    def __init__(
        self,
        registry: Registry,
        model: Model,
        audit: AuditLog | None = None,
        broker: ApprovalBroker | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.registry = registry
        self.model = model
        self.router = Router(registry)
        self.audit = audit if audit is not None else AuditLog()
        self.broker = broker if broker is not None else ApprovalBroker(clock=clock)
        self._system_prompt = build_system_prompt(registry)

    # ---------------------------------------------------------------- step 1: suggest

    def propose(self, session_id: str, text: str) -> Proposal | Refusal:
        """Ask the model what to do about ``text`` and open an approval request if it is valid."""
        sess = _session_tag(session_id)
        try:
            cleaned = self._clean_input(text)
            try:
                raw = self.model.suggest(ModelRequest(self._system_prompt, cleaned))
            except ModelUnavailable as exc:
                raise Refused(RefusalCode.MODEL_UNAVAILABLE, str(exc)) from exc
            suggestion = self.router.route(raw)
            action = self.registry.get(suggestion.action_id)
            assert action is not None  # the router only returns registered actions
            summary = action.summary(suggestion.params)
            approval = self.broker.issue(session_id, action.id, suggestion.params, summary)
        except Refused as refused:
            return self._refuse(
                "refused",
                refused,
                session=sess,
                stage="propose",
                input_chars=len(text) if isinstance(text, str) else 0,
            )

        if not self._log(
            "suggested",
            session=sess,
            action=suggestion.action_id,
            param_keys=sorted(suggestion.params),
            digest=approval.digest,
        ):
            self.broker.deny(approval.request_id, session_id)
            return Refusal(RefusalCode.AUDIT_UNAVAILABLE, "could not write the audit log")
        self._log(
            "approval_issued",
            session=sess,
            action=suggestion.action_id,
            request=approval.request_id,
            ttl_seconds=self.broker.ttl,
        )
        return Proposal(suggestion, approval)

    # ---------------------------------------------------------------- step 2: approve and run

    def approve(self, session_id: str, request_id: str, token: str) -> Execution | Refusal:
        """Redeem an approval and run the stored action once."""
        sess = _session_tag(session_id)
        try:
            grant = self.broker.redeem(request_id, token, session_id)
        except Refused as refused:
            return self._refuse("approval_refused", refused, session=sess, request=request_id)

        action = self.registry.get(grant.action_id)
        try:
            if action is None:
                raise Refused(RefusalCode.UNKNOWN_ACTION, "action was removed from the allowlist")
            params = action.validate(grant.params)
            if action_digest(action.id, params) != grant.digest:
                raise Refused(RefusalCode.SCHEMA_VIOLATION, "params changed after approval")
        except Refused as refused:
            return self._refuse("approval_refused", refused, session=sess, request=request_id)

        # Write the approval down *before* running. No log entry, no execution.
        if not self._log(
            "approved", session=sess, action=action.id, request=request_id, digest=grant.digest
        ):
            return Refusal(RefusalCode.AUDIT_UNAVAILABLE, "could not write the audit log")

        try:
            output = action.handler(dict(params))
            if not isinstance(output, str):
                raise TypeError("handlers must return text")
        except Exception as exc:  # a handler bug must not escape as an unlogged crash
            self._log(
                "execution_failed",
                session=sess,
                action=action.id,
                request=request_id,
                error=type(exc).__name__,
            )
            return Refusal(RefusalCode.HANDLER_FAILED, type(exc).__name__)

        self._log(
            "executed", session=sess, action=action.id, request=request_id, output_chars=len(output)
        )
        return Execution(action.id, output[:MAX_HANDLER_OUTPUT], len(output) > MAX_HANDLER_OUTPUT)

    def deny(self, session_id: str, request_id: str) -> Refusal:
        """The person said no. Always returns a ``Refusal`` so callers can treat it uniformly."""
        closed = self.broker.deny(request_id, session_id)
        if closed:
            self._log("denied", session=_session_tag(session_id), request=request_id)
            return Refusal(RefusalCode.DENIED_BY_HUMAN, "the person declined")
        return self._refuse(
            "approval_refused",
            Refused(RefusalCode.UNKNOWN_REQUEST, "no such pending approval"),
            session=_session_tag(session_id),
            request=request_id,
        )

    # ---------------------------------------------------------------- helpers

    @staticmethod
    def _clean_input(text: object) -> str:
        if not isinstance(text, str):
            raise Refused(RefusalCode.INPUT_EMPTY, "input must be text")
        text = unicodedata.normalize("NFKC", text)
        text = " ".join(text.split())
        if not text:
            raise Refused(RefusalCode.INPUT_EMPTY, "nothing to do")
        if len(text) > MAX_INPUT_CHARS:
            raise Refused(RefusalCode.INPUT_TOO_LONG, f"over {MAX_INPUT_CHARS} characters")
        return text

    def _refuse(self, event: str, refused: Refused, **data: object) -> Refusal:
        self._log(event, code=refused.code.value, **data)
        return Refusal(refused.code, refused.detail)

    def _log(self, event: str, **data: object) -> bool:
        try:
            self.audit.append(event, **data)
        except OSError:
            return False
        return True
