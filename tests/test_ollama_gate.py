"""ModelSwapGate: one resident Ollama chat model, switched by draining and unloading (no real Ollama)."""

import asyncio
import json

import httpx

from tutor.llm.base import ChatMessage, Role
from tutor.llm.ollama_gate import ModelSwapGate
from tutor.llm.ollama_provider import OllamaProvider, ollama_unloader


class Recorder:
    def __init__(self) -> None:
        self.events: list[str] = []
        self.unloaded: list[str] = []

    async def unload(self, model_id: str) -> None:
        self.unloaded.append(model_id)
        self.events.append(f"unload {model_id}")


async def call(gate: ModelSwapGate, rec: Recorder, model: str, name: str, hold: float = 0.02) -> None:
    async with gate.use(model):
        rec.events.append(f"start {name}")
        await asyncio.sleep(hold)
        rec.events.append(f"end {name}")


async def test_same_model_calls_overlap_and_nothing_is_unloaded():
    rec = Recorder()
    gate = ModelSwapGate(rec.unload)
    await asyncio.gather(*(call(gate, rec, "qwen", f"q{i}") for i in range(3)))
    assert rec.events[:3] == ["start q0", "start q1", "start q2"]  # concurrent
    assert rec.unloaded == [] and gate.resident == "qwen"


async def test_switch_waits_for_in_flight_calls_then_unloads_the_old_model():
    rec = Recorder()
    gate = ModelSwapGate(rec.unload)
    first = asyncio.create_task(call(gate, rec, "qwen", "q", hold=0.05))
    await asyncio.sleep(0.01)
    await call(gate, rec, "llama", "l")
    await first
    assert rec.events == ["start q", "end q", "unload qwen", "start l", "end l"]
    assert gate.resident == "llama"


async def test_pending_switch_is_not_starved_by_more_calls_for_the_old_model():
    """The Ollama wedge pattern: background qwen calls keep arriving while llama waits to load."""
    rec = Recorder()
    gate = ModelSwapGate(rec.unload)
    q1 = asyncio.create_task(call(gate, rec, "qwen", "q1", hold=0.05))
    await asyncio.sleep(0.01)
    switch = asyncio.create_task(call(gate, rec, "llama", "l"))
    await asyncio.sleep(0.01)
    q2 = asyncio.create_task(call(gate, rec, "qwen", "q2"))  # arrives after the switch was requested
    await asyncio.gather(q1, switch, q2)
    order = rec.events
    assert order.index("start l") < order.index("start q2")  # the switch went first
    assert order.index("unload qwen") < order.index("start l")
    assert order.index("unload llama") < order.index("start q2")  # and q2 switched back cleanly
    assert rec.unloaded == ["qwen", "llama"]


async def test_abandoned_call_cannot_block_a_switch_forever(caplog):
    rec = Recorder()
    gate = ModelSwapGate(rec.unload, drain_timeout=0.05)
    stuck = asyncio.create_task(call(gate, rec, "qwen", "stuck", hold=10))
    await asyncio.sleep(0.01)
    await asyncio.wait_for(call(gate, rec, "llama", "l"), 2)
    assert "start l" in rec.events and "proceeding" in caplog.text
    stuck.cancel()


async def test_failed_unload_does_not_block_the_next_call(caplog):
    async def broken(model_id):
        raise httpx.ConnectError("down")

    gate = ModelSwapGate(broken)
    rec = Recorder()
    await call(gate, rec, "qwen", "q")
    await call(gate, rec, "llama", "l")
    assert rec.events[-1] == "end l" and "could not unload qwen" in caplog.text


async def test_direct_provider_unloads_through_ollama_before_switching():
    requests: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append((request.url.path, body))
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"done": True, "done_reason": "unload"})
        return httpx.Response(200, json={"message": {"content": "ok"}})

    client = httpx.AsyncClient(base_url="http://ollama", transport=httpx.MockTransport(handler))
    provider = OllamaProvider(client, 6144, gate=ModelSwapGate(ollama_unloader(client)))
    msgs = [ChatMessage(Role.USER, "hi")]
    await provider.complete("qwen", msgs)
    await provider.complete("qwen", msgs)
    await provider.complete("llama", msgs)
    paths = [(path, body.get("model"), body.get("keep_alive")) for path, body in requests]
    assert paths == [
        ("/api/chat", "qwen", "30m"),
        ("/api/chat", "qwen", "30m"),
        ("/api/generate", "qwen", 0),
        ("/api/chat", "llama", "30m"),
    ]
