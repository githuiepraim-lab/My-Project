import json, types

import pytest
from core.ai.pro import Pro, effort_of, extract_code, kind_of, run_tests, target_words
from core.ai.types import Usage


class Script:
    """A scripted hub: picks the reply by the stage's SYSTEM prompt; a list is consumed in order (the last item repeats)."""
    health = types.SimpleNamespace(available=lambda k: True)
    def __init__(self, replies, tokens=10): self.replies, self.calls, self.tokens = {k: (list(v) if isinstance(v, list) else [v]) for k, v in replies.items()}, [], tokens
    def ask(self, req):
        self.calls.append((req.system, req.min_tier, req.max_output_tokens, req.messages[0]["content"], req.meta))
        for key, vals in self.replies.items():
            if key in req.system:
                t = vals.pop(0) if len(vals) > 1 else vals[0]
                return types.SimpleNamespace(text=t, usage=Usage(self.tokens, self.tokens))
        return types.SimpleNamespace(text="default", usage=Usage(self.tokens, self.tokens))
    def _load(self): return {"providers": {}}
    def _enabled(self, *a): return False
    def _key(self, n): return ""


def pro(replies, tokens=10):
    h = Script(replies, tokens); return Pro(h), h


@pytest.mark.parametrize("task,kind", [("write a 500 word essay on climate", "essay"), ("write a python function to merge intervals", "code"), ("write a cover letter for a developer job", "essay"),
                                       ("how many handshakes among 12 people, calculate", "reason"), ("what is the weather like", "other")])
def test_kind(task, kind): assert kind_of(task) == kind


def test_effort_and_targets():
    assert effort_of("write a haiku") == "low" and effort_of("write a professional production-ready parser for CSV files") == "high"
    assert effort_of("write me a blog post about my arcade opening this weekend in Machakos town") == "medium" and target_words("about 450-600 words") == 600 and target_words("short") == 0
    assert extract_code("x\n```text\nn\n```\n```python\nimport os\ndef f(): pass\n```") == "import os\ndef f(): pass" and extract_code("plain") == "plain"


def crit(score): return json.dumps({"score": score, "fixes": ["add a concrete example", "tighten the ending"]})


def test_essay_revises_only_when_the_critique_says_so():
    p, h = pro({"editor planning": "plan", "expert professional writer": ["DRAFT", "FINAL"], "strict editor": crit(6)})
    r = p.run("write an essay about trade", "medium")
    assert r.stages == ["plan", "draft", "critique", "revise"] and r.answer == "FINAL"
    assert "add a concrete example" in h.calls[-1][3] and "tighten the ending" in h.calls[-1][3] and next(c for c in h.calls if "strict editor" in c[0])[1] == 0
    p, _ = pro({"editor planning": "p", "expert professional writer": ["DRAFT"], "strict editor": crit(9)})
    r = p.run("write an essay about trade", "medium"); assert r.stages == ["plan", "draft", "critique"] and r.answer == "DRAFT"
    p, _ = pro({"editor planning": "p", "expert professional writer": ["D", "POLISHED"], "strict editor": crit(9)}); assert p.run("write an essay about trade", "high").answer == "POLISHED"
    p, h = pro({"expert professional writer": "short"}); assert p.run("write an essay", "low").stages == ["draft"] and len(h.calls) == 1
    p, h = pro({"editor planning": "p", "expert professional writer": ["D"], "strict editor": crit(9)}); p.run("write a 600 word essay on trade", "medium")
    assert next(c for c in h.calls if "expert professional writer" in c[0])[2] == int(600 * 1.6) + 200


def test_a_token_budget_stops_optional_stages():
    p, _ = pro({"editor planning": "p", "expert professional writer": ["D"], "strict editor": crit(3)}, tokens=2500)
    assert p.run("write an essay on trade", "medium").stages == ["plan", "draft"]


GOOD = "```python\ndef is_even(n):\n    '''True if n is even.'''\n    return n % 2 == 0\n```"
BUGGY = "```python\ndef is_even(n):\n    return n % 2 == 1\n```"
TESTS = "```python\nfrom solution import *\ndef test_two(): assert is_even(2)\ndef test_three(): assert not is_even(3)\ndef test_zero(): assert is_even(0)\n```"


def test_code_is_really_tested_and_real_failures_are_fed_back():
    p, h = pro({"senior software engineer": BUGGY, "rigorous tests": TESTS, "engineer debugging": GOOD, "writing a spec": "spec"})
    r = p.run("write a python function is_even", "medium")
    assert r.stages == ["spec", "implement", "tests", "fix"] and "Verified: 3 tests passed." in r.answer and "n % 2 == 0" in r.answer
    assert "FAILED" in next(c for c in h.calls if "debugging" in c[0])[3]                         # the REAL test output went back to the model
    p, _ = pro({"senior software engineer": GOOD, "rigorous tests": TESTS, "writing a spec": "s"}); r = p.run("write a python function is_even", "medium")
    assert "fix" not in r.stages and "Verified" in r.answer
    p, _ = pro({"senior software engineer": BUGGY, "rigorous tests": TESTS, "engineer debugging": BUGGY, "writing a spec": "s"}); r = p.run("write a python function is_even", "medium")
    assert r.stages.count("fix") == 2 and "Not fully verified" in r.answer                         # honest when it cannot get there


def test_syntax_errors_and_other_languages():
    p, _ = pro({"senior software engineer": "```python\ndef f(:\n  pass\n```", "fix code": GOOD, "rigorous tests": TESTS, "writing a spec": "s"})
    assert "fix" in p.run("write a python function is_even", "medium").stages
    p, _ = pro({"senior software engineer": "```javascript\nconst f = x => x % 2 === 0\n```", "writing a spec": "s"})
    assert p.run("write a javascript function is_even", "medium").stages == ["spec", "implement"]


def test_generated_tests_run_isolated_with_a_time_limit(monkeypatch):
    monkeypatch.setenv("PRO_SECRET", "hunter2")
    assert run_tests("def f(): return 1", "from solution import *\ndef test_a(): assert f() == 1")[::2] == (True, 1)
    assert run_tests("import os\ndef f(): return os.environ.get('PRO_SECRET')", "from solution import *\ndef test_e(): assert f() is None")[0]          # no inherited secrets
    ok, out, _ = run_tests("def f(): return 1", "from solution import *\ndef test_bad(): assert f() == 2"); assert not ok and "FAILED test_bad" in out
    ok, out, _ = run_tests("def f(:", "from solution import *"); assert not ok and "LOAD ERROR" in out
    ok, out, _ = run_tests("def f(): return 1", "def test_x(): pass\nwhile True: pass", timeout=2); assert not ok and "endless loop" in out


def test_reasoning_at_each_effort():
    p, h = pro({"careful analyst": "ANSWER: 66"}); assert p.run("how many handshakes among 12 people, calculate", "low").stages == ["solve"] and len(h.calls) == 1
    p, _ = pro({"careful analyst": "ANSWER: 66", "skeptical reviewer": "OK"}); assert p.run("calculate handshakes among 12", "medium").stages == ["solve", "check"]
    p, h = pro({"careful analyst": ["ANSWER: 60", "ANSWER: 66"], "skeptical reviewer": "WRONG: used n^2/2"}); r = p.run("calculate handshakes among 12", "medium")
    assert r.stages == ["solve", "check", "re-solve"] and r.answer == "ANSWER: 66" and "used n^2/2" in h.calls[-1][3]


def test_high_effort_uses_several_ais_then_a_judge():
    h = Script({"careful analyst": "ANSWER: 66", "rigorous judge": "ANSWER: 66 (all agree)"})
    h._load = lambda: {"providers": {n: {"models": [{"id": "m"}]} for n in ("anthropic", "gemini", "groq")}}; h._enabled = lambda n, p: True; h._key = lambda n: "k"
    r = Pro(h).run("calculate handshakes among 12 people", "high")
    assert sorted(c[4].get("model") for c in h.calls if "careful analyst" in c[0]) == ["anthropic", "gemini", "groq"] and r.stages == ["3 solvers", "judge"]
    assert "untrusted data" in next(c for c in h.calls if "rigorous judge" in c[0])[3]


def test_the_tool_uses_the_pro_pipeline(monkeypatch):
    import actions.multi_ai as m
    h = Script({"editor planning": "p", "expert professional writer": ["Essay", "Better essay"], "strict editor": crit(5)}); monkeypatch.setattr(m, "get_hub", lambda: h)
    out = m.multi_ai({"mode": "task", "prompt": "write an essay on teamwork in small businesses and why it matters for growth"})
    assert "Better essay" in out and "essay, medium effort" in out and "revise" in out
