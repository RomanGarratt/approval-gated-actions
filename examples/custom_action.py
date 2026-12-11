"""Register your own action and wire the gate into an approval flow.

Run with:  python examples/custom_action.py
"""

from __future__ import annotations

from gated_actions import (
    Action,
    AuditLog,
    Execution,
    FakeModel,
    Gate,
    Proposal,
    Registry,
    Risk,
    choice,
    integer,
)

thermostat = {"mode": "eco", "target": 20}


def set_thermostat(params: dict) -> str:
    """The handler only ever sees params that passed the schema and a human approval."""
    thermostat.update(params)
    return f"Thermostat set to {params['target']} C in {params['mode']} mode."


registry = Registry(
    [
        Action(
            "set_thermostat",
            "Set the thermostat",
            Risk.WRITE,
            set_thermostat,
            (
                integer("target", minimum=16, maximum=26, description="Degrees Celsius"),
                choice("mode", ("eco", "comfort")),
            ),
        )
    ]
)

# Any object with a ``suggest(request) -> str`` method works here, including OllamaModel.
model = FakeModel()
gate = Gate(registry, model, audit=AuditLog())

text = 'make it warmer {"action":"set_thermostat","params":{"target":22,"mode":"comfort"}}'
proposal = gate.propose("living-room-tablet", text)

if isinstance(proposal, Proposal):
    # In a real app: show proposal.summary on a trusted screen, and send the token only there.
    print("Approve?", proposal.summary)
    result = gate.approve(
        "living-room-tablet", proposal.approval.request_id, proposal.approval.token
    )
    print(result.output if isinstance(result, Execution) else result)

too_hot = gate.propose(
    "living-room-tablet", '{"action":"set_thermostat","params":{"target":35,"mode":"comfort"}}'
)
print(too_hot)
print("audit log verifies:", gate.audit.verify().ok)
