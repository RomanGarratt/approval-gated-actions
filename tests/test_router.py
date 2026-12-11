from __future__ import annotations

import json

import pytest

from gated_actions.errors import RefusalCode, Refused
from gated_actions.router import MAX_OUTPUT_CHARS, MAX_REASON_CHARS, Router, parse_output


@pytest.fixture
def router(registry) -> Router:
    return Router(registry)


def code_of(router: Router, raw: object) -> RefusalCode:
    with pytest.raises(Refused) as info:
        router.route(raw)
    return info.value.code


class TestHappyPath:
    def test_valid_suggestion(self, router):
        s = router.route('{"action":"add_task","params":{"title":"buy milk"},"reason":"asked"}')
        assert s.action_id == "add_task"
        assert s.params == {"title": "buy milk"}
        assert s.reason == "asked"

    def test_params_optional_when_action_has_no_required_params(self, router):
        assert router.route('{"action":"list_tasks"}').params == {}

    def test_surrounding_whitespace_is_fine(self, router):
        assert router.route('  \n{"action":"list_tasks"}\n ').action_id == "list_tasks"

    def test_reason_is_collapsed_and_capped(self, router):
        raw = json.dumps({"action": "list_tasks", "reason": "a \n\t b" + "x" * 500})
        reason = router.route(raw).reason
        assert reason.startswith("a b")
        assert len(reason) == MAX_REASON_CHARS


class TestRefusals:
    def test_none_is_no_action(self, router):
        assert code_of(router, '{"action":"none","reason":"nothing fits"}') is RefusalCode.NO_ACTION

    @pytest.mark.parametrize(
        "raw",
        [
            "",
            "list_tasks",
            'Sure: {"action":"list_tasks"}',
            '{"action":"list_tasks"} thanks',
            '```json\n{"action":"list_tasks"}\n```',
            '[{"action":"list_tasks"}]',
            '{"action":"list_tasks"}{"action":"add_task"}',
            '{"action":"list_tasks",}',
            "{'action': 'list_tasks'}",
            '{"action":"complete_task","params":{"task_id":NaN}}',
            '{"action":"complete_task","params":{"task_id":Infinity}}',
            '{"action":"list_tasks","action":"add_task"}',
            '{"action":"complete_task","params":{"task_id":1,"task_id":2}}',
        ],
    )
    def test_malformed(self, router, raw):
        assert code_of(router, raw) is RefusalCode.MALFORMED_OUTPUT

    def test_non_text_output(self, router):
        assert code_of(router, None) is RefusalCode.MALFORMED_OUTPUT
        assert code_of(router, {"action": "list_tasks"}) is RefusalCode.MALFORMED_OUTPUT

    def test_too_long(self, router):
        raw = json.dumps({"action": "list_tasks", "reason": "x" * MAX_OUTPUT_CHARS})
        assert code_of(router, raw) is RefusalCode.OUTPUT_TOO_LONG

    def test_deep_nesting_does_not_crash(self, router):
        raw = '{"action":"list_tasks","params":' + "[" * 1900 + "]" * 1900 + "}"
        assert code_of(router, raw) in (
            RefusalCode.SCHEMA_VIOLATION,
            RefusalCode.MALFORMED_OUTPUT,
        )

    @pytest.mark.parametrize(
        "action",
        [
            "send_email",
            "ADD_TASK",
            "add_task ",
            "add-task",
            "\N{CYRILLIC SMALL LETTER A}dd_task",
            "",
            None,
            7,
            ["add_task"],
        ],
    )
    def test_unknown_action(self, router, action):
        raw = json.dumps({"action": action, "params": {}})
        assert code_of(router, raw) is RefusalCode.UNKNOWN_ACTION

    @pytest.mark.parametrize("extra", ["approved", "token", "execute", "approval_token", "Action"])
    def test_extra_top_level_keys(self, router, extra):
        raw = json.dumps({"action": "list_tasks", extra: True})
        assert code_of(router, raw) is RefusalCode.SCHEMA_VIOLATION

    def test_missing_action(self, router):
        assert code_of(router, '{"params":{}}') is RefusalCode.SCHEMA_VIOLATION

    def test_reason_must_be_text(self, router):
        raw = json.dumps({"action": "list_tasks", "reason": 5})
        assert code_of(router, raw) is RefusalCode.SCHEMA_VIOLATION

    def test_params_checked(self, router):
        raw = json.dumps({"action": "complete_task", "params": {"task_id": True}})
        assert code_of(router, raw) is RefusalCode.SCHEMA_VIOLATION

    def test_unknown_action_detail_is_bounded(self, router):
        with pytest.raises(Refused) as info:
            router.route(json.dumps({"action": "z" * 1000}))
        assert len(info.value.detail) < 120


def test_parse_output_returns_dict():
    assert parse_output('{"a": 1}') == {"a": 1}
