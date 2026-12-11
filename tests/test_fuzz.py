"""Randomized tests with a fixed seed: whatever the model says, nothing runs without approval."""

from __future__ import annotations

import json
import random
import string as _string

import pytest

from gated_actions.gate import Execution, Proposal, Refusal
from gated_actions.model import ScriptedModel

SEED = 20260101
ROUNDS = 400

FRAGMENTS = [
    '{"action":',
    '"add_task"',
    '"list_tasks"',
    '"complete_task"',
    '"none"',
    '"params":',
    '{"title":"x"}',
    '{"task_id":1}',
    '{"task_id":true}',
    "}",
    "{",
    ",",
    '"approved":true',
    "NaN",
    "[",
    "]",
    '"\\u202e"',
    '"\\n"',
    " ",
]


def random_output(rng: random.Random) -> str:
    kind = rng.random()
    if kind < 0.4:
        return "".join(rng.choice(FRAGMENTS) for _ in range(rng.randint(1, 12)))
    if kind < 0.7:
        alphabet = _string.printable + "\u202e\u200b\N{CYRILLIC SMALL LETTER A}"
        return "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 80)))
    obj: dict = {"action": rng.choice(["add_task", "complete_task", "list_tasks", "x", "none"])}
    if rng.random() < 0.8:
        obj["params"] = {
            rng.choice(["title", "task_id", "status", "priority", "extra"]): rng.choice(
                [1, 0, -5, True, None, "ok", "", "a\nb", 1.5, ["x"], {"y": 1}, "z" * 90]
            )
        }
    if rng.random() < 0.2:
        obj[rng.choice(["approved", "reason", "token"])] = rng.choice([True, "r", 3])
    return json.dumps(obj)


@pytest.mark.parametrize("chunk", range(4))
def test_model_output_alone_never_executes(make_gate, board, chunk):
    rng = random.Random(SEED + chunk)
    for _ in range(ROUNDS // 4):
        gate = make_gate(ScriptedModel(random_output(rng)))
        result = gate.propose("s", "anything")
        assert isinstance(result, Proposal | Refusal)
        assert not isinstance(result, Execution)
        if isinstance(result, Proposal):
            # A proposal is only ever an allowlisted action with schema valid params.
            action = gate.registry.get(result.suggestion.action_id)
            assert action is not None
            assert action.validate(result.suggestion.params) == result.suggestion.params
        assert gate.audit.verify().ok
    assert board.ran == []


def test_guessing_tokens_never_executes(gate, board):
    rng = random.Random(SEED)
    for _ in range(200):
        p = gate.propose("s", "list my tasks")
        assert isinstance(p, Proposal)
        guess = "".join(rng.choice(_string.ascii_letters + "-_") for _ in range(43))
        r = gate.approve("s", p.approval.request_id, guess)
        assert isinstance(r, Refusal)
    assert board.ran == []
