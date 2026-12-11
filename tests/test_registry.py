from __future__ import annotations

import pytest

from gated_actions.errors import RefusalCode, Refused, RegistryError
from gated_actions.registry import (
    Action,
    Param,
    Registry,
    Risk,
    action_digest,
    boolean,
    canonical_json,
    choice,
    integer,
    string,
)


def _noop(params: dict) -> str:
    return "ok"


def _refusal(param: Param, value: object) -> RefusalCode:
    with pytest.raises(Refused) as info:
        param.check(value)
    return info.value.code


class TestParamDefinitions:
    def test_string_needs_a_bound(self):
        with pytest.raises(RegistryError):
            Param("title", "string")

    def test_string_bound_is_capped(self):
        with pytest.raises(RegistryError):
            string("title", max_length=5000)

    def test_integer_needs_a_range(self):
        with pytest.raises(RegistryError):
            Param("n", "integer", minimum=1)

    def test_choice_needs_choices(self):
        with pytest.raises(RegistryError):
            choice("c", ())

    def test_unknown_kind(self):
        with pytest.raises(RegistryError):
            Param("x", "float")

    @pytest.mark.parametrize("name", ["", "A", "1abc", "has space", "dash-name", "x" * 60])
    def test_bad_names(self, name):
        with pytest.raises(RegistryError):
            string(name, max_length=5)

    def test_bad_pattern_fails_at_definition(self):
        import re

        with pytest.raises(re.error, match="missing"):
            string("x", max_length=5, pattern="(")


class TestStringParam:
    p = string("title", max_length=10, pattern=r"[a-z ]+")

    def test_accepts(self):
        assert self.p.check("hello") == "hello"

    @pytest.mark.parametrize(
        "value",
        [
            1,
            None,
            b"bytes",
            ["x"],
            "",
            "   ",
            "x" * 11,
            "UPPER",
            "line\nbreak",
            "tab\there",
            "zero\u200bwidth",
            "rtl\u202eoverride",
            "nul\x00",
            "bell\x07",
        ],
    )
    def test_refuses(self, value):
        assert _refusal(self.p, value) is RefusalCode.SCHEMA_VIOLATION

    def test_str_subclass_refused(self):
        class Sneaky(str):
            pass

        assert _refusal(self.p, Sneaky("abc")) is RefusalCode.SCHEMA_VIOLATION

    def test_unicode_letters_allowed_without_pattern(self):
        p = string("note", max_length=20)
        assert p.check("caf\u00e9 na\u00efve") == "caf\u00e9 na\u00efve"


class TestIntegerParam:
    p = integer("n", minimum=1, maximum=10)

    @pytest.mark.parametrize("value", [1, 5, 10])
    def test_accepts(self, value):
        assert self.p.check(value) == value

    @pytest.mark.parametrize("value", [0, 11, -1, True, False, 1.0, "1", None, 10**40])
    def test_refuses(self, value):
        assert _refusal(self.p, value) is RefusalCode.SCHEMA_VIOLATION


class TestBooleanAndChoice:
    def test_boolean(self):
        p = boolean("flag")
        assert p.check(True) is True
        assert p.check(False) is False
        for bad in (1, 0, "true", None):
            assert _refusal(p, bad) is RefusalCode.SCHEMA_VIOLATION

    def test_choice(self):
        p = choice("c", ("a", "b"))
        assert p.check("a") == "a"
        for bad in ("A", "c", 1, None, ["a"]):
            assert _refusal(p, bad) is RefusalCode.SCHEMA_VIOLATION

    def test_describe_mentions_shape_and_optional(self):
        assert "true or false" in boolean("f").describe()
        assert "one of a, b" in choice("c", "ab", required=False).describe()
        assert "optional" in choice("c", "ab", required=False).describe()
        assert "from 1 to 3" in integer("n", minimum=1, maximum=3).describe()
        assert "up to 4" in string("s", max_length=4, description="Short.").describe()
        assert "Short." in string("s", max_length=4, description="Short.").describe()


class TestAction:
    action = Action(
        "do_thing",
        "Do a thing",
        Risk.WRITE,
        _noop,
        (string("name", max_length=5), integer("n", minimum=1, maximum=3, required=False)),
    )

    def test_validate_returns_clean_copy(self):
        raw = {"name": "abc"}
        clean = self.action.validate(raw)
        assert clean == {"name": "abc"}
        assert clean is not raw

    def test_optional_missing_is_fine(self):
        assert self.action.validate({"name": "a"}) == {"name": "a"}

    def test_missing_required(self):
        with pytest.raises(Refused, match="missing required"):
            self.action.validate({"n": 1})

    def test_unknown_key_named_in_detail(self):
        with pytest.raises(Refused, match="extra"):
            self.action.validate({"name": "a", "extra": 1})

    def test_params_must_be_dict(self):
        for bad in (None, [], "name=a", 1):
            with pytest.raises(Refused):
                self.action.validate(bad)

    def test_summary_uses_repr(self):
        assert self.action.summary({"name": "a'b"}) == 'Do a thing (name="a\'b")'
        assert self.action.summary({}) == "Do a thing"

    @pytest.mark.parametrize("bad_id", ["none", "Bad", "x", "with-dash"])
    def test_bad_ids(self, bad_id):
        with pytest.raises(RegistryError):
            Action(bad_id, "t", Risk.READ, _noop)

    def test_duplicate_params(self):
        with pytest.raises(RegistryError):
            Action("ab", "t", Risk.READ, _noop, (boolean("x"), boolean("x")))

    def test_too_many_params(self):
        params = tuple(boolean(f"p{i}") for i in range(9))
        with pytest.raises(RegistryError):
            Action("ab", "t", Risk.READ, _noop, params)

    def test_handler_must_be_callable(self):
        with pytest.raises(RegistryError):
            Action("ab", "t", Risk.READ, "not callable")  # type: ignore[arg-type]


class TestRegistry:
    def test_lookup_is_exact(self, registry):
        assert registry.get("add_task") is not None
        for bad in ("ADD_TASK", "add_task ", " add_task", None, 1, ["add_task"]):
            assert registry.get(bad) is None
            assert bad not in registry

    def test_iteration_and_len(self, registry):
        assert len(registry) == 3
        assert registry.ids() == ("list_tasks", "add_task", "complete_task")
        assert [a.id for a in registry] == list(registry.ids())

    def test_duplicates_refused(self):
        a = Action("ab", "t", Risk.READ, _noop)
        with pytest.raises(RegistryError):
            Registry([a, a])

    def test_empty_refused(self):
        with pytest.raises(RegistryError):
            Registry([])


class TestDigest:
    def test_canonical_json_is_order_independent(self):
        assert canonical_json({"b": 1, "a": 2}) == canonical_json({"a": 2, "b": 1})

    def test_canonical_json_refuses_nan(self):
        with pytest.raises(ValueError, match="JSON compliant"):
            canonical_json({"x": float("nan")})

    def test_digest_changes_with_any_param(self):
        base = action_digest("add_task", {"title": "a"})
        assert base == action_digest("add_task", {"title": "a"})
        assert base != action_digest("add_task", {"title": "b"})
        assert base != action_digest("complete_task", {"title": "a"})
        assert len(base) == 64
