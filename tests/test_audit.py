from __future__ import annotations

import itertools
import json
import os
import stat
import sys

import pytest

from gated_actions.audit import GENESIS, AuditLog, entry_hash, verify_file, verify_lines
from gated_actions.errors import AuditIntegrityError


def filled(path=None, n: int = 5) -> AuditLog:
    log = AuditLog(path, clock=lambda: 0.0)
    for i in range(n):
        log.append("suggested", action="add_task", i=i)
    return log


def lines_of(path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


class TestChain:
    def test_entries_link(self):
        log = filled()
        entries = log.entries()
        assert entries[0]["prev"] == GENESIS
        for before, after in itertools.pairwise(entries):
            assert after["prev"] == before["hash"]
        assert [e["seq"] for e in entries] == list(range(5))
        assert log.head() == entries[-1]["hash"]

    def test_hash_covers_every_field(self):
        entry = filled(n=1).entries()[0]
        for field in ("seq", "ts", "event", "data", "prev"):
            changed = dict(entry)
            changed[field] = "tampered" if field != "seq" else 99
            assert entry_hash(changed) != entry["hash"]

    def test_empty_log_verifies(self):
        result = AuditLog().verify()
        assert result.ok
        assert result.entries == 0
        assert result.head == GENESIS

    def test_unknown_event_refused(self):
        with pytest.raises(ValueError, match="unknown audit event"):
            AuditLog().append("rm_rf")

    def test_data_is_clipped_and_flattened(self):
        log = AuditLog()
        entry = log.append(
            "refused", long="x" * 1000, obj={"nested": "v"}, items=list(range(50)), n=1, f=None
        )
        assert len(entry["data"]["long"]) == 200
        assert isinstance(entry["data"]["obj"], str)
        assert len(entry["data"]["items"]) == 20
        assert entry["data"]["n"] == 1
        assert entry["data"]["f"] is None


class TestFile:
    def test_round_trip_and_resume(self, tmp_path):
        path = tmp_path / "audit.jsonl"
        first = filled(path, 3)
        head = first.head()
        second = AuditLog(path)
        assert second.head() == head
        second.append("executed", action="add_task")
        result = verify_file(path)
        assert result.ok
        assert result.entries == 4

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
    def test_file_is_private(self, tmp_path):
        path = tmp_path / "audit.jsonl"
        filled(path, 1)
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600

    def test_creates_parent_folder(self, tmp_path):
        path = tmp_path / "a" / "b" / "audit.jsonl"
        filled(path, 1)
        assert verify_file(path).ok

    def test_edit_is_detected(self, tmp_path):
        path = tmp_path / "audit.jsonl"
        filled(path)
        lines = lines_of(path)
        entry = json.loads(lines[2])
        entry["data"]["action"] = "delete_everything"
        lines[2] = json.dumps(entry)
        path.write_text("\n".join(lines) + "\n")
        result = verify_file(path)
        assert not result.ok
        assert result.bad_line == 3
        assert "hash" in result.reason

    def test_edit_with_recomputed_hash_breaks_next_link(self, tmp_path):
        path = tmp_path / "audit.jsonl"
        filled(path)
        lines = lines_of(path)
        entry = json.loads(lines[1])
        entry["data"]["action"] = "delete_everything"
        entry["hash"] = entry_hash(entry)
        lines[1] = json.dumps(entry)
        path.write_text("\n".join(lines) + "\n")
        result = verify_file(path)
        assert not result.ok
        assert result.bad_line == 3
        assert "link" in result.reason

    def test_deleted_line_is_detected(self, tmp_path):
        path = tmp_path / "audit.jsonl"
        filled(path)
        lines = lines_of(path)
        del lines[1]
        path.write_text("\n".join(lines) + "\n")
        result = verify_file(path)
        assert not result.ok
        assert result.bad_line == 2

    def test_reordered_lines_are_detected(self, tmp_path):
        path = tmp_path / "audit.jsonl"
        filled(path)
        lines = lines_of(path)
        lines[1], lines[2] = lines[2], lines[1]
        path.write_text("\n".join(lines) + "\n")
        assert not verify_file(path).ok

    def test_truncation_needs_expected_head(self, tmp_path):
        path = tmp_path / "audit.jsonl"
        log = filled(path)
        head = log.head()
        lines = lines_of(path)
        path.write_text("\n".join(lines[:-2]) + "\n")
        assert verify_file(path).ok  # a shorter chain is still a valid chain...
        result = verify_file(path, expect_head=head)  # ...which the stored head catches
        assert not result.ok
        assert result.bad_line is None

    def test_matching_expected_head(self, tmp_path):
        path = tmp_path / "audit.jsonl"
        log = filled(path)
        assert verify_file(path, expect_head=log.head()).ok

    def test_refuses_to_extend_a_tampered_log(self, tmp_path):
        path = tmp_path / "audit.jsonl"
        filled(path)
        lines = lines_of(path)
        path.write_text("\n".join([*lines[:2], "garbage", *lines[3:]]) + "\n")
        with pytest.raises(AuditIntegrityError, match="line 3"):
            AuditLog(path)


class TestVerifyLines:
    good = [json.dumps(e) for e in filled(n=2).entries()]

    @pytest.mark.parametrize(
        ("mutate", "reason"),
        [
            (lambda e: "[1, 2]", "not a JSON object"),
            (lambda e: "", "not valid JSON"),
            (lambda e: json.dumps({**e, "extra": 1}), "unexpected or missing"),
            (lambda e: json.dumps({**e, "seq": 7}), "sequence"),
            (lambda e: json.dumps({**e, "event": "bogus"}), "unknown event"),
        ],
    )
    def test_each_check(self, mutate, reason):
        entry = json.loads(self.good[0])
        result = verify_lines([mutate(entry), self.good[1]])
        assert not result.ok
        assert result.bad_line == 1
        assert reason in result.reason
