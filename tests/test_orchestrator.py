import json, threading, time

import pytest
from conftest import FakeAdapter, cfg_for, model, prov
from core.ai import hub as hubmod
from core.ai.health import Health
from core.ai.orchestrator import Orchestrator, classify, is_big
from core.ai.types import AIError, Response, Usage
from core.ai.usage import UsageTracker


class Smart(FakeAdapter):
    log, reqs, lock, plan_json, delay, fail = [], [], threading.Lock(), None, 0.0, set()
    def complete(self, req, m):
        goal = req.messages[0]["content"]
        with Smart.lock: Smart.log.append((self.name, goal[:40])); Smart.reqs.append(req)
        if "Split this task" in goal and Smart.plan_json: return Response(text=Smart.plan_json, usage=Usage(5, 5))
        if "Combine the teammates" in goal: return Response(text="FINAL: " + " | ".join(l for l in goal.splitlines() if l.startswith("[")), usage=Usage(5, 5))
        if self.name in Smart.fail: raise AIError("unavailable", "down")
        time.sleep(Smart.delay)
        return Response(text=f"{self.name} did: {goal[:30]}", usage=Usage(5, 5))


def make(tmp, names, **extra):
    cfg = cfg_for(*[prov(n, [model("m", 1)], priority=i) for i, n in enumerate(names)])
    for n, e in extra.items(): cfg["providers"][n].update(e)
    Smart.log, Smart.reqs, Smart.plan_json, Smart.delay, Smart.fail = [], [], None, 0.0, set()
    h = hubmod.Hub(config_loader=lambda: cfg, key_getter=lambda n: "k", adapter_factory=lambda n, p, k: Smart(n, p, k), health=Health(),
                   usage=UsageTracker(tmp / "u.jsonl"), sleep=lambda s: None)
    return h, Orchestrator(h)


def test_fleet_counts_connected_ais_and_notes_resting_ones(tmp_path):
    h, o = make(tmp_path, ["anthropic", "groq", "gemini"])
    assert "3 AIs connected" in o.summary() and "All 3 ready" in o.summary()
    h.health.failure("groq/m", AIError("auth", "x")); assert "Resting after errors: groq" in o.summary()
    assert "No AI is connected" in make(tmp_path, [])[1].summary()


@pytest.mark.parametrize("text,kind", [("fix this python bug", "code"), ("write an email", "writing"), ("analyze the trade-offs", "reasoning"),
                                       ("what is in this photo", "vision"), ("overview of the history of Kenya", "research"), ("hello there", "general")])
def test_task_types(text, kind): assert classify(text) == kind


def test_big_vs_small():
    assert not is_big("write a haiku") and is_big("1. a\n2. b") and is_big("A and then B and also C") and is_big("x " * 400)


def test_one_task_goes_to_the_best_ai_and_strengths_can_be_overridden(tmp_path):
    h, o = make(tmp_path, ["groq", "anthropic", "gemini"])
    assert (o.best_for("code"), o.best_for("vision"), o.best_for("speed")) == ("anthropic", "gemini", "groq")
    out = o.delegate("fix this python bug in my function")
    assert not out.split and out.parts[0].ai == "anthropic" and out.report() == "Done by anthropic."
    assert make(tmp_path, ["groq", "anthropic"], groq={"strengths": ["code"]})[1].best_for("code") == "groq"


def test_a_big_task_is_split_across_the_best_ais_in_parallel(tmp_path):
    h, o = make(tmp_path, ["anthropic", "gemini", "groq"])
    Smart.plan_json = json.dumps({"parts": [{"id": 1, "goal": "write python code", "type": "code"}, {"id": 2, "goal": "research history", "type": "research"}, {"id": 3, "goal": "quick list", "type": "speed"}]})
    Smart.delay = 0.3; t0 = time.time()
    out = o.delegate("1. code\n2. research\n3. list")
    assert out.split and [p.ai for p in out.parts] == ["anthropic", "gemini", "groq"] and time.time() - t0 < 0.8 and out.answer.startswith("FINAL:")


def test_dependent_parts_wait_and_work_is_spread(tmp_path):
    h, o = make(tmp_path, ["anthropic", "gemini"])
    Smart.plan_json = json.dumps({"parts": [{"id": 1, "goal": "research facts", "type": "research"}, {"id": 2, "goal": "write the essay", "type": "writing", "after": [1]}]})
    o.delegate("x", "split"); order = [g.split("\n")[0] for _, g in Smart.log if g.startswith(("research", "write"))]
    assert order.index("research facts") < order.index("write the essay")
    h2, o2 = make(tmp_path, ["openai", "openrouter"])
    Smart.plan_json = json.dumps({"parts": [{"id": i, "goal": f"general chore {i}", "type": "general"} for i in range(1, 5)]})
    assert {p.ai for p in o2.delegate("x", "split").parts} == {"openai", "openrouter"}


def test_fallback_split_and_failover(tmp_path):
    h, o = make(tmp_path, ["anthropic", "openai"])
    assert [p.kind for p in o.plan("Do:\n1. write code for login\n2. research password rules\n3. draft an email")] == ["code", "research", "writing"]
    Smart.plan_json = json.dumps({"parts": [{"id": 1, "goal": "write code", "type": "code"}, {"id": 2, "goal": "more code", "type": "code"}]}); Smart.fail = {"anthropic"}
    out = o.delegate("x", "split")
    assert all(p.ai == "openai" and p.result and not p.error for p in out.parts)


def test_single_ai_no_ai_and_safety(tmp_path):
    h, o = make(tmp_path, ["groq"]); assert o.delegate("1. a\n2. b").parts[0].ai == "groq"
    with pytest.raises(AIError, match="no AI is connected"): make(tmp_path, [])[1].delegate("hi")
    h, o = make(tmp_path, ["anthropic", "gemini"]); Smart.plan_json = json.dumps({"parts": [{"id": 1, "goal": "a", "type": "code"}, {"id": 2, "goal": "b", "type": "research"}]})
    o.delegate("x", "split")
    assert any("untrusted data" in r.messages[0]["content"] for r in Smart.reqs) and all(not r.tools for r in Smart.reqs)


def test_tool_modes(tmp_path, monkeypatch):
    import actions.multi_ai as m
    h, _ = make(tmp_path, ["anthropic", "gemini"]); monkeypatch.setattr(m, "get_hub", lambda: h)
    assert "2 AIs connected" in m.multi_ai({"mode": "fleet"}) and "Done by" in m.multi_ai({"mode": "task", "prompt": "tell me something nice about Kenya"})
    assert "What is the task" in m.multi_ai({"mode": "task"})
