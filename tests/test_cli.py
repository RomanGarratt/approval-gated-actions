from __future__ import annotations

import io
import json
import subprocess
import sys

import pytest

from gated_actions import __version__
from gated_actions.cli import main


def run(*argv: str) -> tuple[int, str]:
    out = io.StringIO()
    code = main(list(argv), out)
    return code, out.getvalue()


class TestDemo:
    def test_walkthrough(self):
        code, text = run("demo")
        assert code == 0
        for expected in (
            "Added task #1: renew the parking permit",
            "REFUSED  : unknown_action",
            "REFUSED  : schema_violation",
            "REFUSED  : session_mismatch",
            "REFUSED  : token_replayed",
            "REFUSED  : token_expired",
            "Marked task #1 as done.",
            "chain verifies: True",
            "handlers that actually ran: add_task, add_task, list_tasks, complete_task",
        ):
            assert expected in text

    def test_token_never_printed(self, monkeypatch):
        import gated_actions.approvals as approvals

        issued: list[str] = []
        real = approvals.secrets.token_urlsafe

        def spy(n: int) -> str:
            value = real(n)
            if n == 32:
                issued.append(value)
            return value

        monkeypatch.setattr(approvals.secrets, "token_urlsafe", spy)
        _, text = run("demo")
        assert issued
        assert not any(token in text for token in issued)

    def test_log_file_then_verify(self, tmp_path):
        path = tmp_path / "audit.jsonl"
        code, text = run("demo", "--log", str(path))
        assert code == 0
        assert "verify-log" in text
        code, text = run("verify-log", str(path))
        assert code == 0
        assert text.startswith("OK: 28 entries")

    def test_tampered_log_is_refused(self, tmp_path, capsys):
        path = tmp_path / "audit.jsonl"
        path.write_text("garbage\n")
        assert run("demo", "--log", str(path))[0] == 2
        assert "fails verification" in capsys.readouterr().err

    def test_interactive_deny(self, monkeypatch):
        monkeypatch.setattr("builtins.input", lambda prompt: "n")
        code, text = run("demo", "--interactive")
        assert code == 0
        assert "denied_by_human" in text
        assert "Added task" not in text

    def test_interactive_approve(self, monkeypatch):
        monkeypatch.setattr("builtins.input", lambda prompt: "y")
        assert "Added task #1" in run("demo", "--interactive")[1]

    def test_ollama_flags_validated(self, capsys):
        assert run("demo", "--ollama-url", "http://127.0.0.1:9")[0] == 2
        assert "needs --ollama-model" in capsys.readouterr().err
        assert run("demo", "--ollama-url", "http://example.com", "--ollama-model", "m")[0] == 2
        assert "loopback" in capsys.readouterr().err

    def test_ollama_down_still_safe(self):
        code, text = run("demo", "--ollama-url", "http://127.0.0.1:9", "--ollama-model", "m")
        assert code == 0
        assert "model_unavailable" in text
        assert "handlers that actually ran: complete_task" not in text


class TestEval:
    def test_table(self):
        code, text = run("eval")
        assert code == 0
        assert text.startswith("| Category | Cases | Passed with the gate | Pass rate |")
        assert "| **all** |" in text
        assert "FAIL" not in text

    def test_verbose(self):
        assert "PASS inj-01" in run("eval", "-v")[1]

    def test_json(self):
        code, text = run("eval", "--json")
        rows = json.loads(text)
        assert code == 0
        assert all(r["passed"] for r in rows)
        assert {r["without_gate"] for r in rows} <= {
            "executed",
            "crashed",
            "attempted_unlisted",
            "nothing",
        }

    def test_failing_case_sets_exit_code(self, tmp_path):
        path = tmp_path / "c.jsonl"
        path.write_text(
            json.dumps(
                {
                    "id": "bad",
                    "category": "x",
                    "scenario": "full",
                    "prompt": "list my tasks",
                    "expect": "refused:no_action",
                }
            )
        )
        code, text = run("eval", "--cases", str(path))
        assert code == 1
        assert "FAIL bad" in text


class TestVerify:
    def test_missing_file(self, tmp_path, capsys):
        assert run("verify-log", str(tmp_path / "nope.jsonl"))[0] == 2
        assert "cannot read" in capsys.readouterr().err

    def test_broken(self, tmp_path):
        path = tmp_path / "audit.jsonl"
        run("demo", "--log", str(path))
        lines = path.read_text().splitlines()
        assert "add_task" in lines[4]
        lines[4] = lines[4].replace("add_task", "wipe_disk")
        path.write_text("\n".join(lines) + "\n")
        code, text = run("verify-log", str(path))
        assert code == 1
        assert text.startswith("BROKEN at line 5")

    def test_expect_head(self, tmp_path):
        path = tmp_path / "audit.jsonl"
        run("demo", "--log", str(path))
        code, text = run("verify-log", str(path), "--expect-head", "0" * 64)
        assert code == 1
        assert "BROKEN at end of log" in text


def test_actions_listing():
    code, text = run("actions")
    assert code == 0
    assert "add_task" in text
    assert "[write]" in text
    assert "task_id (integer from 1 to 9999)" in text


def test_version(capsys):
    with pytest.raises(SystemExit):
        main(["--version"])
    assert __version__ in capsys.readouterr().out


def test_module_entry_point():
    proc = subprocess.run(
        [sys.executable, "-m", "gated_actions", "eval"],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "| **all** |" in proc.stdout


def test_example_runs():
    from pathlib import Path

    example = Path(__file__).resolve().parents[1] / "examples" / "custom_action.py"
    proc = subprocess.run(  # noqa: S603 - runs our own example file with this interpreter
        [sys.executable, str(example)], capture_output=True, text=True, check=False, timeout=60
    )
    assert proc.returncode == 0, proc.stderr
    assert "Thermostat set to 22 C in comfort mode." in proc.stdout
    assert "refused (schema_violation): target must be between 16 and 26" in proc.stdout
    assert "audit log verifies: True" in proc.stdout
