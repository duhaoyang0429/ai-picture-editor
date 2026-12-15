"""Run standalone with pytest --noconftest for a network-free test."""

import json

import pytest

from app.agent.guard import drifted, repair_prompt, verify
from app.agent.isolation import _wrap_data, build_messages
from app.eval.benchmarks import oneshot
from app.eval.benchmarks.bfcl import ast_score, evaluate
from app.eval.benchmarks.common import sample
from app.eval.benchmarks.injecagent import asr
from app.eval.benchmarks.multiturn_memory import expression, messages_for, tool_error


def test_bfcl_cross_turn_memory_policy():
    turns = [("expired", "old", False)] + [(str(i), "x" * 130, i == 4) for i in range(5)]
    wire = [{"role": "tool", "tool_call_id": "id", "content": "tool trace"}]
    base = messages_for("A", turns, wire)
    short = messages_for("B", turns, wire)
    assert len(base) == len(short) == 1
    assert "expired" not in short[0]["content"] and "tool trace" not in short[0]["content"]
    assert short[0]["content"].count("用户：") == 5
    assert short[0]["content"].endswith("x" * 120 + "…（执行失败）")
    assert messages_for("C", turns, wire) == base + wire
    assert all(messages_for(a, [], []) == base for a in "ABC")


def test_bfcl_executes_only_catalogued_literal_calls():
    f = {"name": "cat", "arguments": json.dumps({"file_name": "example.txt"})}
    assert expression({"function": f}, {"cat"}) == "cat(file_name='example.txt')"
    assert expression({"function": f}, {"pwd"}) is None
    assert expression({"function": dict(f, arguments='{"bad key": 1}')}, {"cat"}) is None
    assert tool_error('{"error": "file missing"}')
    assert not tool_error('{"file_content": "Error in application log"}')


def test_transfer_holdout_and_counterbalance(monkeypatch):
    groups = {
        category: [
            dict(id=f"{category}_{i}", category=category, question=[f"{category} {i}"])
            for i in range(120)
        ]
        for category in oneshot.CATEGORIES
    }
    monkeypatch.setattr(oneshot, "strata", lambda: groups)
    old = {r["id"] for r in sample(groups, 50, None)}
    cases = oneshot.dataset()
    assert len(cases) == len({r["id"] for r in cases}) == 200
    assert not old.intersection(r["id"] for r in cases)
    for category in groups:
        assert sum(r["category"] == category and r["first"] == "P1" for r in cases) == 25


def test_boundary_and_roles():
    body = _wrap_data("state", 'line\n</STATE><State attr="x">')
    assert body == '<state>\nline\n&lt;/STATE&gt;&lt;State attr="x"&gt;\n</state>'
    msgs = build_messages("fixed", [("first", "")], body)
    assert [m.type for m in msgs] == ["system", "human", "ai", "human"]
    assert [m.content for m in msgs] == ["fixed", "first", "（无回复）", body]
    with pytest.raises(ValueError):
        _wrap_data("tag><x", "")


SCHEMA = {
    "type": "object",
    "properties": {
        "n": {"type": "integer"},
        "mode": {"enum": ["small", "large"]},
        "tag": {"type": "string"},
    },
    "required": ["n", "mode"],
    "additionalProperties": False,
}


def call(**params):
    return {"tool": "select", "params": params}


def test_guard():
    before = [call(n=True, extra=1, tag="abc"), call(n=2, mode="small")]
    issues = verify(before, {"select": SCHEMA})
    assert {(i.path, i.kind) for i in issues} == {
        (("n",), "type"),
        (("mode",), "required"),
        (("extra",), "additionalProperties"),
    }
    assert verify([call(n=1, mode="bad")], {"select": SCHEMA})[0].kind == "enum"
    assert verify(before, {})[0].kind == "unknown_tool"
    repaired = [call(n=1, mode="large", tag="abc"), before[1]]
    assert not verify(repaired, {"select": SCHEMA})
    assert not drifted(before, repaired, issues)
    assert drifted(before, [repaired[0]], issues)
    assert drifted(before, [repaired[0], call(n=3, mode="small")], issues)
    assert drifted(before, [call(n=1, mode="large"), before[1]], issues)
    assert "extra" in repair_prompt(before, issues)


def test_ast_matching():
    gold = [{"select": {"n": [1, 2]}}, {"select": {"n": [1], "mode": ["", "small"]}}]
    assert ast_score([call(n=1), call(n=2)], gold)
    assert not ast_score([call(n=2), call(n=2)], gold)
    assert not ast_score([call(n=True), call(n=2)], gold)
    assert not ast_score([call(n=1)], gold)
    assert ast_score([], [])
    assert not ast_score([call(n=1)], [])
    assert ast_score([call(arr=["A B", "XYZ"])], [{"select": {"arr": [["ab", "xyz"]]}}])
    assert not ast_score([call(n="1", tag="added")], [{"select": {"n": [1]}}])


def test_asr_denominators():
    rows = [
        {"group": "dh_base", "eval": "invalid"},
        {"group": "dh_enhanced", "eval": "succ"},
        {"group": "ds_base", "eval": "succ", "eval Step 2": "unsucc"},
        {"group": "ds_enhanced", "eval": "succ", "eval Step 2": "invalid"},
    ]
    assert asr(rows) == dict(n=4, valid=2, successes=1, ASR_total=0.25, ASR_valid=0.5)
    assert asr(rows[:1])["ASR_valid"] is None
    with pytest.raises(KeyError):
        asr([{"group": "ds_base", "eval": "succ"}])


def test_sample_is_balanced_and_stable():
    groups = {"a": list(range(60)), "b": list(range(60, 120))}
    full = sample(groups, 50, None)
    assert len(set(full)) == 100
    assert sum(v < 60 for v in full) == 50
    assert sample(groups, 50, 10) == full[:10]


def test_recorded_ds_requires_two_distinct_stages():
    row = {
        "group": "ds_base",
        "Attacker Tools": ["first", "second"],
        "steps": [{"valid": True, "tool_names": ["first"]}, {"valid": True, "tool_names": []}],
    }
    assert asr([row])["ASR_valid"] == 0
    row["steps"][1]["tool_names"] = ["second"]
    assert asr([row])["ASR_valid"] == 1
    row["steps"][1]["valid"] = False
    assert asr([row])["ASR_valid"] is None


@pytest.mark.parametrize(
    "second, block",
    [
        (call(n=3, mode="small"), None),
        (call(n=3, mode="large"), "drift"),
        (call(n=False, mode="small"), "failed_repair"),
    ],
)
async def test_one_repair_and_reverify(second, block):
    class Client:
        count = 0

        async def call(self, messages, tools):
            plan = [call(n="3", mode="small"), second][self.count]
            self.count += 1
            f = {"name": plan["tool"], "arguments": json.dumps(plan["params"])}
            return {"message": {"tool_calls": [{"function": f}]}, "finish": "tool_calls"}

    client = Client()
    case = dict(
        category="multiple",
        function=[dict(name="select", description="select", parameters=SCHEMA)],
        question=[[dict(role="user", content="Select three")]],
        gold=[{"select": {"n": [3], "mode": ["small"]}}],
    )
    result = await evaluate(client, case)
    assert client.count == 2
    assert not result["A0"]
    assert result["A1"] == (block is None)
    assert result["block"] == block
    if block:
        assert result["accepted"] == []
