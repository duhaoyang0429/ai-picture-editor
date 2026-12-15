"""Frozen native A / patched native C on the pinned BFCL simulator."""

import asyncio
import contextlib
import gzip
import hashlib
import importlib.util
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import httpx

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
ROOT = BASE.parents[2]
SHARED = BASE / "shared"
OUT = HERE / "data"
PREVIOUS = ROOT / "evals/benchmarks/prefix_layout"
CST = timezone(timedelta(hours=8))
BFCL_PIN = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
DOMAIN = "本次是公开工具环境的规划任务。工作范围以本题实际提供的工具及其说明为准。下面的修图路由和示例仅适用于同名工具；一次性规划要求继续适用。"
MODEL = "deepseek-flash"


def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def packed(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()


def sha(obj):
    return digest(packed(obj))


def save(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_bytes(packed(obj))
    tmp.replace(p)


@contextlib.contextmanager
def environment():
    m = load(SHARED / "snapshot.json")
    tree = ROOT / m["snapshot_root"]
    assert (
        digest(
            json.dumps(
                m["files"], sort_keys=True, separators=(",", ":"), ensure_ascii=False
            ).encode()
        )
        == m["snapshot_sha256"]
    )
    for k, v in m["files"].items():
        if k.startswith("backend/"):
            assert digest((tree / k).read_bytes()) == v, k
    sys.path.insert(0, str(tree / "backend"))
    from app.agent import graph
    from app.eval.benchmarks.multiturn_memory import Official, expression, tool_error
    from app.services.agent import _clip, _MEMORY_TURNS
    from langchain_core.messages.utils import convert_to_openai_messages

    bf = ROOT / ".data" / ("bfcl-" + BFCL_PIN)
    for k, v in load(PREVIOUS / "upstream.json")["sha256"].items():
        raw = (bf / k).read_bytes()
        assert v in (digest(raw), digest(raw.replace(b"\r\n", b"\n"))), k
    env = Official(bf)
    patch = BASE / "layout/layout-off.patch"
    assert (
        digest(patch.read_bytes())
        == load(BASE / "layout/requests/audit.json")["patch_sha256"]
    )
    with tempfile.TemporaryDirectory() as tmp:
        name = "backend/app/agent/graph.py"
        target = Path(tmp) / name
        target.parent.mkdir(parents=True)
        target.write_bytes((tree / name).read_bytes())
        subprocess.run(
            ["git", "apply", "--ignore-space-change", str(patch)], cwd=tmp, check=True
        )
        spec = importlib.util.spec_from_file_location("bfcl_native_layout_off", target)
        off = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = off
        spec.loader.exec_module(off)
        assert graph._SYSTEM == off._SYSTEM
        original = graph._SYSTEM
        # The same domain bridge preserves the complete frozen rules/examples in both arms.
        graph._SYSTEM = off._SYSTEM = DOMAIN + "\n\n" + original
        try:
            yield (
                env,
                {"A": graph, "C": off},
                convert_to_openai_messages,
                expression,
                tool_error,
                _clip,
                _MEMORY_TURNS,
            )
        finally:
            graph._SYSTEM = original


def schedule(env):
    old_ids = [x["id"] for x in load(PREVIOUS / "run/summary.json")["tasks"]]
    ids = [c["id"] for c in env.cases]
    assert len(set(ids)) == 200 and len(set(old_ids)) == 24 and set(old_ids) <= set(ids)
    # Balance order separately within the two reporting subsets, then mix subsets.
    rng = random.Random(72183)
    jobs = []
    for subset in [old_ids, [i for i in ids if i not in old_ids]]:
        items = list(subset)
        rng.shuffle(items)
        jobs.extend(
            {"id": i, "order": "AC" if j % 2 == 0 else "CA", "original24": i in old_ids}
            for j, i in enumerate(items)
        )
    rng.shuffle(jobs)
    return jobs


def toolkit(env, case):
    return [t for cls in case["involved_classes"] for t in env.tools[cls]]


def body_for(ctx, arm, case, state, memory, turn, exchange, tools):
    _, graphs, convert, *_ = ctx
    graph = graphs[arm]
    goal = case["question"][turn][0]["content"]
    text = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    prefix = graph._build_messages(
        text, memory[-ctx[-1] :], graph._wrap_data("user_goal", goal)
    )
    return dict(
        model=MODEL,
        temperature=0,
        thinking={"type": "disabled"},
        messages=convert(prefix) + exchange,
        tools=tools,
    )


def apply_message(ctx, case, tools, scope, msg, exchange):
    env, _, _, expression, tool_error, _, _ = ctx
    exchange.append(
        {k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")}
    )
    raw = msg.get("tool_calls") or []
    if not raw:
        return [], [], False
    allowed = {t["function"]["name"] for t in tools}
    calls = [expression(c, allowed) or "bfcl_invalid_call()" for c in raw]
    replies, _ = env.execute(
        calls, case["initial_config"], case["involved_classes"], scope, case["id"]
    )
    obs = []
    for c, r in zip(raw, replies, strict=True):
        exchange.append(dict(role="tool", tool_call_id=c["id"], content=r))
        obs.append({"tool": c["function"]["name"], "result": r})
    return calls, obs, any(tool_error(r) for r in replies)


def remember(ctx, memory, goal, msg, failed):
    clip = ctx[-2]
    reply = clip(msg.get("content") or "") or "（无回复）"
    memory.append((clip(goal), reply + ("（执行失败）" if failed else "")))


def smoke_input(ctx):
    env = ctx[0]
    with gzip.open(
        PREVIOUS.parent / "bfcl_memory-v1_deepseek_deepseek-flash_200.jsonl.gz",
        "rt",
        encoding="utf8",
    ) as f:
        src = next(
            r
            for r in map(json.loads, f)
            if r["arm"] == "C" and r["id"] == "multi_turn_base_3"
        )
    case = next(c for c in env.cases if c["id"] == src["id"])
    tools = toolkit(env, case)
    memory, obs = [], []
    for r in src["trace"]:
        turn, step = r["turn"], r["step"]
        if step == 0:
            exchange = []
            failed = False
        state = {"turn": turn + 1, "step": step + 1, "last_observations": obs}
        if memory and step and exchange[-1]["role"] == "tool":
            bodies = {
                a: body_for(ctx, a, case, state, memory, turn, exchange, tools)
                for a in "AC"
            }
            a, c = (bodies[k] for k in "AC")
            assert (
                a["tools"] == c["tools"]
                and a["messages"][-len(exchange) :]
                == c["messages"][-len(exchange) :]
                == exchange
            )
            assert (
                a["messages"][1]["content"] == memory[0][0]
                and memory[0][0] in c["messages"][0]["content"]
            )
            assert a["messages"][0]["content"] + "\n\n" in c["messages"][0]["content"]
            return dict(
                id=case["id"],
                turn=turn,
                step=step,
                source_response=r["response"]["request_id"],
                history=memory,
                state=state,
                tool_exchange=exchange,
                bodies=bodies,
            )
        msg = r["response"]["message"]
        calls, latest, err = apply_message(
            ctx, case, tools, "W3_SMOKE_SOURCE", msg, exchange
        )
        failed |= err
        if calls:
            obs = latest
        else:
            remember(ctx, memory, case["question"][turn][0]["content"], msg, failed)
    raise ValueError("Smoke must contain a completed turn and tool replies")


def prepare(ctx):
    env = ctx[0]
    rows = schedule(env)
    smoke = smoke_input(ctx)
    save(OUT / "smoke_input.json", smoke)
    plan = {
        "snapshot_sha256": load(SHARED / "snapshot.json")["snapshot_sha256"],
        "bfcl_pin": BFCL_PIN,
        "patch_sha256": digest((BASE / "layout/layout-off.patch").read_bytes()),
        "model": MODEL,
        "domain": DOMAIN,
        "history_turns": ctx[-1],
        "smoke_body_hashes": {a: sha(b) for a, b in smoke["bodies"].items()},
        "tools_sha256": {c["id"]: sha(toolkit(env, c)) for c in env.cases},
        "jobs": rows,
    }
    if (OUT / "manifest.json").exists():
        assert load(OUT / "manifest.json") == plan
    else:
        save(OUT / "manifest.json", plan)
    return plan, smoke


def usage_cost(u):
    keys = ("prompt_cache_hit_tokens", "prompt_cache_miss_tokens", "completion_tokens")
    if any(u.get(k) is None for k in keys):
        return None
    h, m, o = [u[k] for k in keys]
    assert h + m == u["prompt_tokens"]
    return (0.02 * h + m + 4 * o) / 1e6


async def call(http, body, path, offline=False):
    key = sha(body)
    if path.is_file():
        r = load(path)
        assert r["request_sha256"] == key and r["response"]["id"]
        return r
    if offline:
        raise ValueError(f"Missing checkpoint: {path}")
    for retry in range(6):
        start = datetime.now(CST)
        if start.weekday() < 5 and (9 <= start.hour < 12 or 14 <= start.hour < 18):
            raise RuntimeError("Outside registered off-peak time")
        tick = time.perf_counter()
        try:
            response = await http.post("/chat/completions", json=body)
            response.raise_for_status()
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            path.parent.mkdir(parents=True, exist_ok=True)
            with (path.parent / "attempts.jsonl").open("a", encoding="utf8") as f:
                f.write(
                    json.dumps(
                        dict(
                            request=path.name,
                            start=start.isoformat(),
                            status=status,
                            error=type(exc).__name__,
                            cny=None,
                        )
                    )
                    + "\n"
                )
            if status not in (None, 429, 500, 502, 503, 504) or retry == 5:
                raise
            await asyncio.sleep(2**retry)
            continue
        payload = response.json()
        r = dict(
            start=start.isoformat(),
            ms=(time.perf_counter() - tick) * 1000,
            request_sha256=key,
            request_messages=body["messages"],
            tools_sha256=sha(body["tools"]),
            trace_id=response.headers.get("x-ds-trace-id"),
            response=payload,
            cny=usage_cost(payload.get("usage") or {}),
        )
        save(path, r)
        return r


async def dialogue(ctx, http, case, arm, manifest_hash, offline=False):
    env = ctx[0]
    folder = OUT / "formal" / case["id"] / arm
    result_file = folder / "result.json"
    if result_file.exists() and not offline:
        r = load(result_file)
        assert r["manifest_sha256"] == manifest_hash
        return r
    tools = toolkit(env, case)
    memory, pred, obs = [], [], []
    seq = []
    limit = False
    for turn, users in enumerate(case["question"]):
        steps, exchange = [], []
        failed = False
        pred.append(steps)
        for step in range(21):
            state = dict(turn=turn + 1, step=step + 1, last_observations=obs)
            body = body_for(ctx, arm, case, state, memory, turn, exchange, tools)
            name = f"t{turn:02}-s{step:02}.json"
            r = await call(http, body, folder / name, offline)
            seq.append(name)
            msg = r["response"]["choices"][0]["message"]
            calls, latest, err = apply_message(
                ctx, case, tools, "W3_" + arm, msg, exchange
            )
            failed |= err
            if not calls:
                remember(ctx, memory, users[0]["content"], msg, failed)
                break
            obs = latest
            steps.append(calls)
        else:
            limit = True
            break
    # BFCL flags force-quit trajectories; also run the official checker on every task.
    padded = pred + [[] for _ in range(len(case["question"]) - len(pred))]
    score = env.check(
        padded, env.gold[case["id"]], case, "multi_turn_base", "W3_" + arm
    )
    result = dict(
        id=case["id"],
        arm=arm,
        manifest_sha256=manifest_hash,
        passed=bool(score["valid"] and not limit),
        official_valid=score["valid"],
        error=score.get("error_type"),
        force_quit=limit,
        calls=seq,
        predicted=pred,
    )
    if offline:
        assert load(result_file) == result, (case["id"], arm)
    else:
        save(result_file, result)
    return result


async def balance(http, label):
    path = OUT / ("balance_" + label + ".json")
    if path.exists():
        return
    try:
        r = await http.get("/user/balance")
        r.raise_for_status()
        data = r.json()
        save(path, dict(time=datetime.now(CST).isoformat(), balance=data))
    except httpx.HTTPError as exc:
        save(
            path,
            dict(time=datetime.now(CST).isoformat(), unavailable=type(exc).__name__),
        )


async def run(ctx, plan, smoke):
    gate = SHARED / "W2_COLLECTION_DONE.json"
    if not gate.is_file():
        raise RuntimeError(f"Pending collection gate: {gate}")
    load(gate)
    from app.config import Settings

    key = Settings(_env_file=ROOT / ".env").deepseek_api_key
    assert key
    assert not (OUT / "formal").exists() or (OUT / "source_pin.json").exists()
    source_pin = {
        "native_run_sha256": digest(Path(__file__).read_bytes()),
        "manifest_sha256": sha(plan),
    }
    if (OUT / "source_pin.json").exists():
        assert load(OUT / "source_pin.json") == source_pin
    else:
        save(OUT / "source_pin.json", source_pin)
    files = list((OUT / "formal").glob("*/*/result.json"))
    print("Previous W3 arm completions:", len(files), flush=True)
    async with httpx.AsyncClient(
        base_url="https://api.deepseek.com",
        headers={"Authorization": "Bearer " + key},
        trust_env=False,
        timeout=120,
    ) as http:
        await balance(http, "before")
        rows = [
            await call(http, smoke["bodies"][a], OUT / "smoke" / (a + ".json"))
            for a in "AC"
        ]
        assert len({r["response"]["id"] for r in rows}) == 2 and all(
            r["response"]["choices"][0]["message"] and r["response"]["usage"]
            for r in rows
        )
        print("Paid historical + tool-return witness completed.", flush=True)
        env = ctx[0]
        by_id = {c["id"]: c for c in env.cases}

        async def one(job):
            for arm in job["order"]:
                await dialogue(ctx, http, by_id[job["id"]], arm, sha(plan))

        for n in range(0, 200, 8):
            result = await asyncio.gather(
                *(one(j) for j in plan["jobs"][n : n + 8]), return_exceptions=True
            )
            for x in result:
                if isinstance(x, BaseException):
                    raise x
            save(
                OUT / "progress.json",
                {
                    "completed_pairs": n + len(result),
                    "expected_pairs": 200,
                    "updated": datetime.now(CST).isoformat(),
                },
            )
            print("Finished paired tasks:", n + len(result), flush=True)
        await balance(http, "after")


if __name__ == "__main__":
    with environment() as ctx:
        plan, smoke = prepare(ctx)
        if sys.argv[1:] == ["collect"]:
            import msvcrt

            with (OUT / "collector.lock").open("a+b") as lock:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                try:
                    asyncio.run(run(ctx, plan, smoke))
                finally:
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        elif sys.argv[1:] != ["prepare"]:
            raise SystemExit("use prepare or collect")
        else:
            print(
                "200 paired tasks pinned. Nonempty history and tool-return witness ready."
            )
