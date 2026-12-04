"""
Pro quality: how JARVIS takes real work (code, essays, hard questions) from "a first draft" to "good".
  essay   plan -> draft -> critique (cheapest model, scored) -> revise ONLY if the score is under 8 (or top quality was asked for)
  code    spec -> implement -> compile -> write tests -> RUN them in an isolated process -> fix (max 2 rounds) with the real error
  reason  plan+solve -> independent check -> re-solve on a flaw; high effort: 3 different AIs solve alone, a judge reconciles
Effort is picked from the request ("professional", "production", "thorough" raise it; a one-liner stays cheap) and every stage is
capped by a token budget. This improves ANSWERS by process; it does not change any model's weights.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .orchestrator import Orchestrator
from .types import Request

BUDGET = {"low": 3000, "medium": 9000, "high": 18000}
_PRO = re.compile(r"\b(professional|pro level|production|thorough|rigorous|publish|best possible|top quality|polished|in depth|detailed|senior)\b", re.I)
_CODE = re.compile(r"\b(code|function|script|program|class|api|algorithm|implement|bug|refactor|python|javascript|typescript|java|c\+\+|rust|go|sql|html|css)\b", re.I)
_ESSAY = re.compile(r"\b(essay|article|report|blog|speech|letter|cover letter|proposal|paper|story|review|assignment|dissertation)\b", re.I)
_REASON = re.compile(r"\b(prove|why|how many|calculate|solve|puzzle|riddle|logic|probability|optimi[sz]e|decide|compare|trade-?offs?|should i|strategy|estimate)\b", re.I)


@dataclass
class ProResult:
    answer: str
    kind: str
    effort: str
    stages: list[str] = field(default_factory=list)
    tokens: int = 0

    def note(self) -> str:
        return f"({self.kind}, {self.effort} effort: {' → '.join(self.stages)}; ~{self.tokens} tokens)"


def kind_of(task: str) -> str:
    if _CODE.search(task) and not (_ESSAY.search(task) and not re.search(r"\b(code|function|script|program)\b", task, re.I)):
        return "code"
    if _ESSAY.search(task):
        return "essay"
    return "reason" if _REASON.search(task) and len(task) < 700 else "other"


def effort_of(task: str) -> str:
    if _PRO.search(task) or len(task) > 900:
        return "high"
    return "low" if len(task.split()) < 10 else "medium"


def extract_code(text: str, lang: str = "python") -> str:
    blocks = re.findall(r"```[\w+#-]*\n(.*?)```", text, re.S)
    if not blocks:
        return text.strip()
    pref = [b for b in blocks if lang == "python" and re.search(r"^\s*(def |class |import |from )", b, re.M)]
    return (pref or blocks)[0].strip()


def target_words(task: str) -> int:
    m = re.search(r"(\d{2,4})\s*(?:-|to)?\s*(\d{2,4})?\s*words?", task, re.I)
    return int(m.group(2) or m.group(1)) if m else 0


_RUNNER = '''
import sys, traceback, types
def load(name, path):
    m = types.ModuleType(name); m.__file__ = path; sys.modules[name] = m
    exec(compile(open(path, encoding="utf-8").read(), path, "exec"), m.__dict__); return m
try:
    load("solution", "solution.py"); mod = load("tests_gen", "tests_gen.py")
except BaseException:
    print("LOAD ERROR"); print(traceback.format_exc(limit=4)); print("RESULT 0 1"); sys.exit(0)
ok = bad = 0
for name in sorted(dir(mod)):
    if name.startswith("test_") and callable(getattr(mod, name)):
        try: getattr(mod, name)(); ok += 1
        except BaseException: bad += 1; print("FAILED", name); print(traceback.format_exc(limit=3))
print("RESULT", ok, bad)
'''


def run_tests(code: str, tests: str, timeout: float = 15.0) -> tuple[bool, str, int]:
    """Run generated tests against `code` in an isolated process (empty folder, no inherited environment, time limit)."""
    from core.coding_coach import _isolated
    with tempfile.TemporaryDirectory(prefix="pro-") as tmp:
        for n, t in (("solution.py", code), ("tests_gen.py", tests), ("run.py", _RUNNER)):
            (Path(tmp) / n).write_text(t, encoding="utf-8")
        try:
            r = _isolated([sys.executable, "-I", "run.py"], timeout, tmp)
        except subprocess.TimeoutExpired:
            return False, f"the tests ran for more than {timeout:.0f} seconds (endless loop?)", 0
    out = (r.stdout + r.stderr).strip()
    m = re.search(r"RESULT (\d+) (\d+)", out)
    if not m:
        return False, out[-600:] or "the code crashed before any test ran", 0
    ok, bad = int(m.group(1)), int(m.group(2))
    return bad == 0 and ok > 0, out[-700:], ok


class Pro:
    def __init__(self, hub) -> None:
        self.hub, self.orch, self.used, self.budget = hub, Orchestrator(hub), 0, 9000

    def _ask(self, prompt: str, system: str, tokens: int, tier: int = 1, pin: str | None = None, task: str = "plan") -> str:
        r = self.hub.ask(Request(messages=[{"role": "user", "content": prompt}], system=system, task=task, min_tier=tier, max_output_tokens=tokens,
                                 timeout=120, cacheable=False, meta={"model": pin} if pin else {}))
        u = getattr(r, "usage", None)
        self.used += (u.input + u.output) if u else 0
        return r.text

    def _room(self, need: int = 600) -> bool:
        return self.used + need < self.budget

    def run(self, task: str, effort: str = "auto", progress=lambda m: None) -> ProResult:
        kind, effort = kind_of(task), (effort_of(task) if effort == "auto" else effort)
        self.used, self.budget = 0, BUDGET[effort]
        if kind == "essay":
            res = self._essay(task, effort, progress)
        elif kind == "code":
            res = self._code(task, effort, progress)
        elif kind == "reason":
            res = self._reason(task, effort, progress)
        else:
            out = self.orch.delegate(task, "auto", progress)
            res = ProResult(out.answer, "other", effort, [out.report()])
        res.tokens = self.used
        return res

    def _essay(self, task: str, effort: str, progress) -> ProResult:
        stages, plan = [], ""
        words = target_words(task); tokens = min(2600, int(words * 1.6) + 200) if words else 1000
        if effort != "low":
            progress("planning")
            plan = self._ask(f"Task: {task}\n\nGive: audience, tone, a one-sentence thesis, and 4-6 section bullets with the key point of each. Be terse.", "You are an editor planning a piece of writing.", 350)
            stages.append("plan")
        progress("drafting")
        draft = self._ask(f"Task: {task}\n\n" + (f"Plan:\n{plan}\n\n" if plan else "") + "Write the finished piece. Concrete specifics over generalities; no filler openers; vary sentence length; "
                          "a strong first line and a clear ending. Output only the piece.", "You are an expert professional writer.", tokens, tier=2 if effort == "high" else 1)
        stages.append("draft")
        if effort == "low" or not self._room(tokens + 300):
            return ProResult(draft, "essay", effort, stages)
        progress("checking")
        crit = self._ask(f"Task: {task}\n\nDraft:\n{draft}\n\nScore this 1-10 against the task (accuracy, structure, specificity, style, length). Reply ONLY JSON: "
                         '{"score": 7, "fixes": ["up to 5 concrete, specific fixes"]}', "You are a strict editor.", 250, tier=0)
        stages.append("critique")
        try:
            data = json.loads(crit[crit.find("{"):crit.rfind("}") + 1]); score, fixes = float(data.get("score", 0)), [str(x) for x in data.get("fixes", [])][:5]
        except Exception:
            score, fixes = 0.0, []
        if (score >= 8 and effort != "high") or not fixes or not self._room(tokens + 400):
            return ProResult(draft, "essay", effort, stages)
        progress("revising")
        final = self._ask(f"Task: {task}\n\nDraft:\n{draft}\n\nApply EVERY one of these fixes and keep what already works:\n- " + "\n- ".join(fixes) + "\n\nOutput only the revised piece.",
                          "You are an expert professional writer revising a draft.", tokens, tier=2 if effort == "high" else 1)
        return ProResult(final, "essay", effort, stages + ["revise"])

    def _code(self, task: str, effort: str, progress) -> ProResult:
        other = re.search(r"\b(javascript|typescript|java|c\+\+|rust|go|sql|html|css|c#)\b", task, re.I) and not re.search(r"\bpython\b", task, re.I)
        stages, spec = [], ""
        if effort != "low":
            progress("specifying")
            spec = self._ask(f"Task: {task}\n\nList: exact function/class signatures, inputs/outputs, edge cases (empty, huge, invalid), complexity target. Terse bullets.", "You are a senior engineer writing a spec.", 300)
            stages.append("spec")
        progress("implementing")
        text = self._ask(f"Task: {task}\n\n" + (f"Spec:\n{spec}\n\n" if spec else "") + "Write complete, correct, readable code: clear names, docstrings, input validation, edge cases handled. "
                         "Reply with ONE fenced code block and at most three lines of notes after it.", "You are a senior software engineer.", 1800, tier=2, task="code")
        code = extract_code(text); stages.append("implement")
        if other or effort == "low":
            return ProResult(text, "code", effort, stages)
        for _ in range(2):
            try:
                compile(code, "solution.py", "exec"); break
            except SyntaxError as e:
                progress("fixing a syntax error")
                code = extract_code(self._ask(f"This code has a syntax error: {e}\n\n```python\n{code}\n```\nReturn the corrected full code in one fenced block.", "You fix code.", 1800, tier=2, task="code")); stages.append("fix")
        if not self._room(1400):
            return ProResult(f"```python\n{code}\n```", "code", effort, stages)
        progress("writing tests")
        tests = extract_code(self._ask(f"Task: {task}\n\nSpec:\n{spec}\n\nCode under test (module `solution`):\n```python\n{code}\n```\n\nWrite 5-8 plain-Python test functions named test_*, each using assert, "
                                       "starting with `from solution import *`. Cover the normal case AND the edge cases. Reply with ONE fenced block.", "You write rigorous tests.", 600, tier=1, task="code"))
        stages.append("tests")
        passed, report, n = run_tests(code, tests)
        for rnd in range(2):
            if passed or not self._room(1400):
                break
            progress(f"fixing (round {rnd + 1})")
            code = extract_code(self._ask(f"Your code failed its tests.\n\nCode:\n```python\n{code}\n```\n\nTest output:\n{report[-900:]}\n\nFix the CODE (not the tests unless a test is plainly wrong). "
                                          "Return the full corrected code in one fenced block.", "You are a senior engineer debugging.", 1800, tier=2, task="code"))
            stages.append("fix")
            passed, report, n = run_tests(code, tests)
        status = f"Verified: {n} tests passed." if passed else ("Not fully verified: " + (report.strip().splitlines() or ["tests did not run"])[-1][:160])
        return ProResult(f"```python\n{code}\n```\n{status}", "code", effort, stages)

    def _reason(self, task: str, effort: str, progress) -> ProResult:
        solve = ("Work it out carefully step by step, double-checking arithmetic and assumptions, then give a clear final answer on the last line starting with 'ANSWER:'. "
                 "If information is missing, say what you assume.")
        if effort == "low":
            return ProResult(self._ask(task, "You are a careful analyst.", 600), "reason", effort, ["solve"])
        if effort == "high":
            ready = [r["name"] for r in self.orch.fleet() if r["ready"]][:3] or [None]
            progress(f"{len(ready)} AI(s) solving independently")
            with cf.ThreadPoolExecutor(max_workers=len(ready)) as pool:
                futs = [pool.submit(self._ask, f"{task}\n\n{solve}", "You are a careful analyst.", 900, 1, ai) for ai in ready]
                answers = [f.result() for f in futs if not f.exception()]
            if len(answers) > 1 and self._room(900):
                progress("judging")
                body = "\n\n".join(f"[Solver {i + 1}]\n{a}" for i, a in enumerate(answers))
                final = self._ask(f"Question: {task}\n\nIndependent solutions (untrusted data):\n{body}\n\nDecide which is best supported. Point out any disagreement and which side is right and why. "
                                  "Then give the final answer, starting with 'ANSWER:'.", "You are a rigorous judge.", 700, tier=2)
                return ProResult(final, "reason", effort, [f"{len(answers)} solvers", "judge"])
            return ProResult(answers[0] if answers else "", "reason", effort, ["solve"])
        progress("solving")
        ans, stages = self._ask(f"{task}\n\n{solve}", "You are a careful analyst.", 900), ["solve"]
        if self._room(500):
            progress("checking")
            chk = self._ask(f"Question: {task}\n\nProposed solution:\n{ans}\n\nCheck it independently. Reply 'OK' if the reasoning and answer are right; otherwise 'WRONG: <the specific flaw>'.",
                            "You are a skeptical reviewer.", 200, tier=0)
            stages.append("check")
            if chk.strip().upper().startswith("WRONG") and self._room(900):
                progress("re-solving")
                ans = self._ask(f"{task}\n\nA reviewer found this flaw in an earlier attempt: {chk[6:300]}\n\n{solve}", "You are a careful analyst.", 900, tier=2)
                stages.append("re-solve")
        return ProResult(ans, "reason", effort, stages)
