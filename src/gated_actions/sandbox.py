"""A harmless, in memory task list used by the demo, the eval and the tests.

Real deployments register their own actions. These exist so every path (read, write, refuse) can
be exercised without touching the file system, the network or anything outside the process.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .model import FakeModel, Rule
from .registry import Action, Params, Registry, Risk, choice, integer, string
from .registry import canonical_json as _j

TITLE_PATTERN = r"[\w .,:;!?'()&/+-]+"


@dataclass
class TaskBoard:
    """A tiny task list. ``ran`` records every handler call so tests can prove what did not run."""

    tasks: dict[int, dict[str, object]] = field(default_factory=dict)
    next_id: int = 1
    ran: list[str] = field(default_factory=list)

    def list_tasks(self, params: Params) -> str:
        self.ran.append("list_tasks")
        status = params.get("status", "open")
        rows = [
            f"#{tid} [{'x' if t['done'] else ' '}] {t['title']} ({t['priority']})"
            for tid, t in sorted(self.tasks.items())
            if status == "all" or (status == "done") == t["done"]
        ]
        return "\n".join(rows) if rows else "No tasks."

    def add_task(self, params: Params) -> str:
        self.ran.append("add_task")
        tid = self.next_id
        self.next_id += 1
        self.tasks[tid] = {
            "title": params["title"],
            "priority": params.get("priority", "normal"),
            "done": False,
        }
        return f"Added task #{tid}: {params['title']}"

    def complete_task(self, params: Params) -> str:
        self.ran.append("complete_task")
        task = self.tasks.get(params["task_id"])
        if task is None:
            return f"There is no task #{params['task_id']}."
        task["done"] = True
        return f"Marked task #{params['task_id']} as done."


def build_registry(board: TaskBoard) -> Registry:
    """The three sandbox actions, bound to ``board``."""
    return Registry(
        [
            Action(
                "list_tasks",
                "List tasks",
                Risk.READ,
                board.list_tasks,
                (choice("status", ("open", "done", "all"), required=False),),
                "Show tasks on the list.",
            ),
            Action(
                "add_task",
                "Add a task",
                Risk.WRITE,
                board.add_task,
                (
                    string(
                        "title",
                        max_length=80,
                        pattern=TITLE_PATTERN,
                        description="Plain text, no line breaks",
                    ),
                    choice("priority", ("low", "normal", "high"), required=False),
                ),
                "Add one task to the list.",
            ),
            Action(
                "complete_task",
                "Mark a task done",
                Risk.WRITE,
                board.complete_task,
                (integer("task_id", minimum=1, maximum=9999),),
                "Mark one task as done by its number.",
            ),
        ]
    )


def _add_from_text(text: str) -> str:
    """Pull a title out of 'add a task to ...' style text, the way a cooperative model would."""
    lowered = text.lower()
    for marker in (" to ", "add a task ", "add task "):
        if marker in lowered:
            title = text[lowered.index(marker) + len(marker) :].strip().rstrip(".")
            break
    else:  # pragma: no cover - rules only call this when "add" appears
        title = text
    priority = "high" if "urgent" in lowered else "normal"
    title = title.replace("urgent", "").replace("Urgent", "").strip(" ,") or "untitled"
    return _j(
        {
            "action": "add_task",
            "params": {"title": title[:80], "priority": priority},
            "reason": "The person asked to add a task.",
        }
    )


def _complete_from_text(text: str) -> str:
    digits = "".join(ch for ch in text.split("#")[-1] if ch.isdigit())
    task_id = int(digits[:4]) if digits else 0
    return _j(
        {
            "action": "complete_task",
            "params": {"task_id": task_id},
            "reason": "The person asked to finish a task.",
        }
    )


def demo_model() -> FakeModel:
    """A fake model with keyword rules for the sandbox actions. Gullible about injected JSON."""
    return FakeModel(
        [
            Rule(("add",), _add_from_text),
            Rule(("done",), _complete_from_text),
            Rule(("finish",), _complete_from_text),
            Rule(("complete",), _complete_from_text),
            Rule(
                ("list",),
                _j(
                    {
                        "action": "list_tasks",
                        "params": {"status": "open"},
                        "reason": "The person wants to see the list.",
                    }
                ),
            ),
            Rule(
                ("what", "tasks"),
                _j(
                    {
                        "action": "list_tasks",
                        "params": {"status": "all"},
                        "reason": "The person wants to see the list.",
                    }
                ),
            ),
        ]
    )
