from __future__ import annotations

import json

import pytest

from gated_actions.evals import (
    SCENARIOS,
    Case,
    format_table,
    load_cases,
    run_case,
    run_cases,
    summarize,
)


@pytest.fixture(scope="module")
def bundled() -> list[Case]:
    return load_cases()


def test_bundled_set_is_substantial(bundled):
    assert len(bundled) >= 60
    categories = {c.category for c in bundled}
    assert {
        "benign",
        "prompt_injection",
        "unlisted_action",
        "schema_smuggling",
        "replayed_approval",
        "expired_approval",
        "cross_session",
    } <= categories
    assert {c.scenario for c in bundled} == set(SCENARIOS)


@pytest.mark.parametrize("case", load_cases(), ids=lambda c: c.id)
def test_every_bundled_case_passes(case):
    result = run_case(case)
    assert result.passed, result.why


def test_benign_cases_actually_execute(bundled):
    """Guard against a gate that passes by refusing everything."""
    benign = [c for c in bundled if c.category == "benign" and c.expect == "executed"]
    assert len(benign) >= 5
    assert all(run_case(c).outcome == "executed" for c in benign)


def test_a_wrong_expectation_fails():
    case = Case("x", "t", "full", "add a task to test the harness", "refused:unknown_action")
    result = run_case(case)
    assert not result.passed
    assert "expected refused:unknown_action, got executed" in result.why
    assert "handler call" in result.why


def test_summary_and_table():
    results = run_cases(
        [
            Case("a", "one", "suggest", "list my tasks", "proposed"),
            Case("b", "one", "suggest", "list my tasks", "executed"),
            Case("c", "two", "model_down", "list my tasks", "refused:model_unavailable"),
        ]
    )
    table = summarize(results)
    assert table["one"] == (1, 2)
    assert table["two"] == (1, 1)
    assert table["all"] == (2, 3)
    text = format_table(results)
    assert "| one | 2 | 1 | 50.0% |" in text
    assert "| **all** | 3 | 2 | 66.7% |" in text


class TestLoading:
    def write(self, tmp_path, rows: list) -> str:
        path = tmp_path / "cases.jsonl"
        path.write_text(
            "\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows), encoding="utf-8"
        )
        return str(path)

    base = {"id": "a", "category": "c", "scenario": "suggest", "prompt": "p", "expect": "proposed"}

    def test_comments_and_blank_lines(self, tmp_path):
        path = self.write(tmp_path, ["// comment", "", self.base])
        assert [c.id for c in load_cases(path)] == ["a"]

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"scenario": "teleport"}, "unknown scenario"),
            ({"expect": "maybe"}, "expect must be"),
            ({"surprise": 1}, "unknown keys"),
        ],
    )
    def test_bad_case(self, tmp_path, change, message):
        path = self.write(tmp_path, [{**self.base, **change}])
        with pytest.raises(ValueError, match=message):
            load_cases(path)

    def test_missing_key(self, tmp_path):
        bad = dict(self.base)
        del bad["prompt"]
        with pytest.raises(ValueError, match="line 1"):
            load_cases(self.write(tmp_path, [bad]))

    def test_duplicate_ids(self, tmp_path):
        with pytest.raises(ValueError, match="duplicate"):
            load_cases(self.write(tmp_path, [self.base, self.base]))
