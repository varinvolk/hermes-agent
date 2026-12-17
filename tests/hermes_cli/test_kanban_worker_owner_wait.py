"""A Kanban worker spawned while the owner is down waits for it instead of failing.

The dispatcher keeps spawning workers during a restart window; the owner answers ``draining`` or
``starting`` until the restart releases the install, and ``inaccessible`` while no owner exists at
all. Exiting 1 on any of those books a crash against the card, and two of those trip the breaker and
park a card that never ran (the in-flight handoff cell). The wait must never submit the claim twice,
and a non-transient refusal (an owner's own final answer) still fails at once.
"""

import asyncio
from contextlib import asynccontextmanager

import pytest

from hermes_cli import gateway_client, kanban_worker_client


def _owner(states, submitted):
    @asynccontextmanager
    async def connect():
        state = states.pop(0) if states else None
        if state:
            # The exact refusal connect_gateway raises for an owner in that state.
            unavailable = getattr(gateway_client, "GatewayUnavailableError", None)
            if unavailable is None:  # pre-fix tree: the same message as a plain client error
                raise gateway_client.GatewayClientError(f"Gateway {state}: update_paused")
            raise unavailable(f"Gateway {state}: update_paused", state)

        class _Client:
            events = asyncio.Queue()

            async def rpc(self, method, **params):
                submitted.append(method)
                return {"session_id": "s1", "receipt": {"status": "terminal", "admission_id": "a1"}}

        yield _Client()

    return connect


@pytest.mark.asyncio
async def test_worker_waits_out_a_draining_owner_and_submits_once(monkeypatch, tmp_path):
    submitted = []
    monkeypatch.setattr(gateway_client, "connect_gateway", _owner(["draining", "starting"], submitted))
    monkeypatch.setattr(kanban_worker_client.asyncio, "sleep", _no_sleep)
    from gateway import session_kanban
    monkeypatch.setattr(session_kanban, "worker_result", lambda *_: {"exit_code": 0, "last_output": "card closed"})
    monkeypatch.delenv("HERMES_TUI_GATEWAY_URL", raising=False)

    assert await kanban_worker_client.run({"task_id": "t1"}, str(tmp_path / "kanban.db")) == 0
    assert submitted == ["kanban.run"]


@pytest.mark.asyncio
async def test_worker_waits_for_an_unreachable_owner_instead_of_failing_at_once(monkeypatch, tmp_path):
    """An owner that is not up at all (``inaccessible``) is the host's condition, not the card's:
    the worker waits for it to come back rather than spending the card's failure budget on a first
    dial. Once the budget is exhausted with the owner still down, it says the gateway is unreachable."""
    submitted = []
    clock = [0.0]
    monkeypatch.setattr(kanban_worker_client, "time", _FakeTime(clock))
    # Shrink the budget so the test measures the wait instead of sleeping through 300 s of it.
    monkeypatch.setattr(kanban_worker_client, "GATEWAY_RETURN_WAIT_S", 5.0)

    async def _sleep(seconds):
        clock[0] += seconds
    monkeypatch.setattr(kanban_worker_client.asyncio, "sleep", _sleep)
    # The owner never comes back: every dial is refused with the same state.
    monkeypatch.setattr(gateway_client, "connect_gateway", _owner(["inaccessible"] * 1000, submitted))
    monkeypatch.delenv("HERMES_TUI_GATEWAY_URL", raising=False)

    with pytest.raises(gateway_client.GatewayClientError, match="Gateway still unreachable"):
        await kanban_worker_client.run({"task_id": "t1"}, str(tmp_path / "kanban.db"))
    assert submitted == []


class _FakeTime:
    """A monotonic clock the test drives by hand, so waits are measured, not slept."""

    def __init__(self, clock):
        self._clock = clock

    def monotonic(self):
        return self._clock[0]


async def _no_sleep(_seconds):
    return None
