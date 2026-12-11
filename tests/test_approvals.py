from __future__ import annotations

import threading

import pytest

from gated_actions.approvals import DEFAULT_TTL, ApprovalBroker
from gated_actions.errors import RefusalCode, Refused
from gated_actions.registry import action_digest

PARAMS = {"title": "water the plants"}


@pytest.fixture
def broker(clock) -> ApprovalBroker:
    return ApprovalBroker(clock=clock)


def issue(broker: ApprovalBroker, session: str = "s1", params: dict | None = None):
    return broker.issue(session, "add_task", dict(params or PARAMS), "Add a task")


def code(fn, *args) -> RefusalCode:
    with pytest.raises(Refused) as info:
        fn(*args)
    return info.value.code


class TestIssue:
    def test_issue_binds_everything(self, broker, clock):
        p = issue(broker)
        assert p.session_id == "s1"
        assert p.action_id == "add_task"
        assert p.digest == action_digest("add_task", PARAMS)
        assert p.expires_at == clock.now + DEFAULT_TTL
        assert len(p.token) >= 40
        assert p.request_id != p.token

    def test_tokens_and_ids_are_unique(self, broker):
        a, b = issue(broker), issue(broker)
        assert a.token != b.token
        assert a.request_id != b.request_id

    def test_token_is_not_stored_in_clear(self, broker):
        p = issue(broker)
        stored = repr(broker._pending)
        assert p.token not in stored

    def test_pending_limit_per_session(self, broker):
        for _ in range(broker.max_pending):
            issue(broker)
        assert code(issue, broker) is RefusalCode.TOO_MANY_PENDING
        issue(broker, session="s2")  # other sessions are not affected

    def test_expired_requests_free_the_limit(self, broker, clock):
        for _ in range(broker.max_pending):
            issue(broker)
        clock.advance(DEFAULT_TTL)
        issue(broker)
        assert broker.pending_count("s1") == 1

    def test_session_required(self, broker):
        with pytest.raises(ValueError, match="session_id"):
            broker.issue("", "add_task", {}, "x")

    @pytest.mark.parametrize(("ttl", "pending"), [(0, 1), (-1, 1), (10, 0)])
    def test_bad_config(self, ttl, pending):
        with pytest.raises(ValueError, match="must be"):
            ApprovalBroker(ttl=ttl, max_pending=pending)


class TestRedeem:
    def test_success_returns_exact_grant(self, broker):
        p = issue(broker)
        g = broker.redeem(p.request_id, p.token, "s1")
        assert (g.action_id, g.params, g.digest) == ("add_task", PARAMS, p.digest)

    def test_single_use(self, broker):
        p = issue(broker)
        broker.redeem(p.request_id, p.token, "s1")
        assert code(broker.redeem, p.request_id, p.token, "s1") is RefusalCode.TOKEN_REPLAYED

    def test_wrong_session(self, broker):
        p = issue(broker)
        assert code(broker.redeem, p.request_id, p.token, "s2") is RefusalCode.SESSION_MISMATCH

    def test_wrong_session_burns_the_request(self, broker):
        p = issue(broker)
        code(broker.redeem, p.request_id, p.token, "s2")
        assert code(broker.redeem, p.request_id, p.token, "s1") is RefusalCode.TOKEN_REPLAYED

    def test_wrong_token(self, broker):
        p = issue(broker)
        assert code(broker.redeem, p.request_id, "guess", "s1") is RefusalCode.TOKEN_INVALID

    def test_wrong_token_burns_the_request(self, broker):
        p = issue(broker)
        code(broker.redeem, p.request_id, "guess", "s1")
        assert code(broker.redeem, p.request_id, p.token, "s1") is RefusalCode.TOKEN_REPLAYED

    def test_token_from_another_request(self, broker):
        a, b = issue(broker), issue(broker)
        assert code(broker.redeem, a.request_id, b.token, "s1") is RefusalCode.TOKEN_INVALID

    def test_unknown_request(self, broker):
        p = issue(broker)
        assert code(broker.redeem, "nope", p.token, "s1") is RefusalCode.UNKNOWN_REQUEST

    def test_expiry_boundary(self, broker, clock):
        p = issue(broker)
        clock.advance(DEFAULT_TTL - 0.001)
        broker.redeem(p.request_id, p.token, "s1")
        q = issue(broker)
        clock.advance(DEFAULT_TTL)
        assert code(broker.redeem, q.request_id, q.token, "s1") is RefusalCode.TOKEN_EXPIRED

    def test_long_expired_becomes_unknown(self, broker, clock):
        p = issue(broker)
        clock.advance(DEFAULT_TTL * 3)
        broker.pending_count()  # triggers pruning
        assert code(broker.redeem, p.request_id, p.token, "s1") is RefusalCode.UNKNOWN_REQUEST

    def test_concurrent_redeem_only_one_wins(self, broker):
        p = issue(broker)
        wins: list[object] = []
        losses: list[RefusalCode] = []
        barrier = threading.Barrier(16)

        def worker():
            barrier.wait()
            try:
                wins.append(broker.redeem(p.request_id, p.token, "s1"))
            except Refused as exc:
                losses.append(exc.code)

        threads = [threading.Thread(target=worker) for _ in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(wins) == 1
        assert losses == [RefusalCode.TOKEN_REPLAYED] * 15

    def test_spent_memory_is_bounded(self, clock):
        from gated_actions import approvals

        broker = ApprovalBroker(clock=clock, max_pending=1)
        for _ in range(approvals._SPENT_MEMORY + 10):
            p = issue(broker)
            broker.redeem(p.request_id, p.token, "s1")
        assert len(broker._spent) == approvals._SPENT_MEMORY


class TestDeny:
    def test_deny_closes_and_burns(self, broker):
        p = issue(broker)
        assert broker.deny(p.request_id, "s1") is True
        assert code(broker.redeem, p.request_id, p.token, "s1") is RefusalCode.TOKEN_REPLAYED

    def test_other_session_cannot_deny(self, broker):
        p = issue(broker)
        assert broker.deny(p.request_id, "s2") is False
        broker.redeem(p.request_id, p.token, "s1")

    def test_deny_unknown(self, broker):
        assert broker.deny("nope", "s1") is False


def test_pending_count(broker):
    issue(broker)
    issue(broker, session="s2")
    assert broker.pending_count() == 2
    assert broker.pending_count("s1") == 1
