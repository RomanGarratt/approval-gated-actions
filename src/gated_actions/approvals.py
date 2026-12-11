"""Single use, session bound, time limited approval tokens.

When the router accepts a suggestion, the broker opens a *pending request* and returns two values:
a request id and a secret token. The token goes to the person (on screen, in a push notification,
wherever the approval UI lives) and must never be placed in the model's context. Approving means
presenting the request id, the token and the session id within the time limit.

Properties, each covered by tests:

* **Single use.** A request is removed the first time anyone tries to redeem it, whether that
  attempt succeeds or not. A second attempt gets ``token_replayed``.
* **Session bound.** The session that asked is the only one that can approve.
* **Time limited.** Requests expire after ``ttl`` seconds (120 by default).
* **Bound to the exact action.** The broker stores the validated action and params and their
  digest. Approval runs what was shown, and nothing supplied at approval time can change it.
* **Constant time comparison.** Only a SHA-256 of the token is stored, and it is compared with
  ``hmac.compare_digest``.
* **Bounded.** At most ``max_pending`` open requests per session, so a looping model cannot
  flood the person with approval prompts.

Burning a request on a failed attempt is deliberate fail closed behaviour: a guessed or stolen
token gets one try, after which the person simply asks again.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from .errors import RefusalCode, Refused
from .registry import Params, action_digest

DEFAULT_TTL = 120.0
DEFAULT_MAX_PENDING = 3
_SPENT_MEMORY = 4096


@dataclass(frozen=True)
class PendingApproval:
    """What the person is asked to approve. ``token`` is the secret they hold."""

    request_id: str
    token: str
    session_id: str
    action_id: str
    params: Params
    digest: str
    summary: str
    expires_at: float


@dataclass(frozen=True)
class _Stored:
    token_hash: bytes
    session_id: str
    action_id: str
    params: Params
    digest: str
    expires_at: float


@dataclass(frozen=True)
class Grant:
    """A redeemed approval: the exact action and params that may now run, once."""

    request_id: str
    session_id: str
    action_id: str
    params: Params
    digest: str


def _hash(token: str) -> bytes:
    return hashlib.sha256(token.encode("utf-8")).digest()


class ApprovalBroker:
    """Issues and redeems approval tokens. Thread safe."""

    def __init__(
        self,
        ttl: float = DEFAULT_TTL,
        max_pending: int = DEFAULT_MAX_PENDING,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if ttl <= 0:
            raise ValueError("ttl must be positive")
        if max_pending < 1:
            raise ValueError("max_pending must be at least 1")
        self.ttl = ttl
        self.max_pending = max_pending
        self._clock = clock
        self._lock = threading.Lock()
        self._pending: dict[str, _Stored] = {}
        self._spent: OrderedDict[str, None] = OrderedDict()

    def issue(
        self, session_id: str, action_id: str, params: Params, summary: str
    ) -> PendingApproval:
        """Open a pending request for an already validated action."""
        if not session_id:
            raise ValueError("session_id is required")
        now = self._clock()
        with self._lock:
            self._prune(now)
            open_for_session = sum(
                1
                for s in self._pending.values()
                if s.session_id == session_id and s.expires_at > now
            )
            if open_for_session >= self.max_pending:
                raise Refused(
                    RefusalCode.TOO_MANY_PENDING,
                    f"{open_for_session} approvals already waiting in this session",
                )
            request_id = secrets.token_urlsafe(12)
            token = secrets.token_urlsafe(32)
            digest = action_digest(action_id, params)
            expires = now + self.ttl
            self._pending[request_id] = _Stored(
                _hash(token), session_id, action_id, dict(params), digest, expires
            )
        return PendingApproval(
            request_id, token, session_id, action_id, dict(params), digest, summary, expires
        )

    def redeem(self, request_id: str, token: str, session_id: str) -> Grant:
        """Consume a pending request. Returns a ``Grant`` or raises ``Refused``."""
        now = self._clock()
        with self._lock:
            if request_id in self._spent:
                raise Refused(RefusalCode.TOKEN_REPLAYED, "this approval was already used")
            stored = self._pending.pop(request_id, None)
            if stored is None:
                raise Refused(RefusalCode.UNKNOWN_REQUEST, "no such pending approval")
            self._mark_spent(request_id)
        # Checks run after the request is consumed: every path below leaves it unusable.
        if not hmac.compare_digest(stored.session_id.encode(), session_id.encode()):
            raise Refused(RefusalCode.SESSION_MISMATCH, "approval belongs to a different session")
        if not hmac.compare_digest(stored.token_hash, _hash(token)):
            raise Refused(RefusalCode.TOKEN_INVALID, "token does not match")
        if now >= stored.expires_at:
            raise Refused(RefusalCode.TOKEN_EXPIRED, "approval window has closed")
        return Grant(request_id, stored.session_id, stored.action_id, stored.params, stored.digest)

    def deny(self, request_id: str, session_id: str) -> bool:
        """The person said no. Returns ``True`` if a pending request in that session was closed."""
        with self._lock:
            stored = self._pending.get(request_id)
            if stored is None or not hmac.compare_digest(
                stored.session_id.encode(), session_id.encode()
            ):
                return False
            del self._pending[request_id]
            self._mark_spent(request_id)
            return True

    def pending_count(self, session_id: str | None = None) -> int:
        now = self._clock()
        with self._lock:
            self._prune(now)
            return sum(
                1
                for s in self._pending.values()
                if s.expires_at > now and (session_id is None or s.session_id == session_id)
            )

    def _prune(self, now: float) -> None:
        # Expired requests stop counting against the pending limit, but they are kept long
        # enough to report "expired" rather than "unknown": only drop ones well past expiry.
        for rid in [r for r, s in self._pending.items() if now >= s.expires_at + self.ttl]:
            del self._pending[rid]

    def _mark_spent(self, request_id: str) -> None:
        self._spent[request_id] = None
        while len(self._spent) > _SPENT_MEMORY:
            self._spent.popitem(last=False)
