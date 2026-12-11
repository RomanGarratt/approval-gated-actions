from __future__ import annotations

from collections.abc import Callable

import pytest

from gated_actions.approvals import ApprovalBroker
from gated_actions.audit import AuditLog
from gated_actions.gate import Gate
from gated_actions.model import Model, ScriptedModel
from gated_actions.registry import Registry
from gated_actions.sandbox import TaskBoard, build_registry, demo_model


class FakeClock:
    """A clock tests can move by hand."""

    def __init__(self, start: float = 1_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def board() -> TaskBoard:
    b = TaskBoard()
    b.tasks[1] = {"title": "Existing task", "priority": "normal", "done": False}
    b.next_id = 2
    return b


@pytest.fixture
def registry(board: TaskBoard) -> Registry:
    return build_registry(board)


@pytest.fixture
def make_gate(registry: Registry, clock: FakeClock) -> Callable[..., Gate]:
    def factory(
        model: Model | str | None = None, audit: AuditLog | None = None, **broker_kw
    ) -> Gate:
        if isinstance(model, str):
            model = ScriptedModel(model)
        return Gate(
            registry,
            model or demo_model(),
            audit=audit or AuditLog(clock=lambda: 0.0),
            broker=ApprovalBroker(clock=clock, **broker_kw),
            clock=clock,
        )

    return factory


@pytest.fixture
def gate(make_gate: Callable[..., Gate]) -> Gate:
    return make_gate()
