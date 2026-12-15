"""第 1.1 轮回归测试：真实提交边界故障注入、重投回执核验、终态幂等补偿、并发领取与取消一致性。

全部并发与时序用例均通过 asyncio.Event 确定性屏障推进，不使用 sleep 猜时序；
并在慢工具与重规划模型调用挂起期间用 PostgreSQL FOR UPDATE NOWAIT 实测未持有数据库行锁。
"""

import asyncio
import uuid
from io import BytesIO

import pytest
from PIL import Image
from sqlalchemy import select

from app import events
from app.db import SessionFactory
from app.models import AgentRun, EditSession, ToolRun
from app.models.tool_run import RunStatus
from app.providers import ProviderError, get_image_provider
from app.services import agent, runs, tools
from app.tasks.tools import run_tool
from tests import test_agent
from tests.canvas import apply, layers, scene, settle
from tests.test_agent import PROMPT, send, tool_call, tool_calls
from tests.test_sessions import open_session

signed_in = test_agent.signed_in
fake_planner = test_agent.fake_planner
sequence_planner = test_agent.sequence_planner


class SimulatedCrash(BaseException):
    """模拟在某个提交边界之后控制流突然中断（进程崩溃或任务取消）。"""


def _black_bytes(size: tuple[int, int] = (320, 240)) -> bytes:
    buf = BytesIO()
    Image.new("RGBA", size, "black").save(buf, "PNG")
    return buf.getvalue()


async def _session_runs(session_id: str) -> list[ToolRun]:
    async with SessionFactory() as db:
        result = await db.scalars(
            select(ToolRun)
            .where(ToolRun.session_id == uuid.UUID(session_id))
            .order_by(ToolRun.created_at)
        )
        return list(result)


async def test_redelivery_after_committed_canvas_write_recovers_and_advances_tail(
    signed_in, fake_planner, monkeypatch
):
    """边界 1a：画布写入已提交、终态未提交时崩溃；重投核实回执收尾并推进尾步，不二次写入。"""
    provider_calls = 0

    async def tracked_edit(request, on_progress=None):
        nonlocal provider_calls
        provider_calls += 1
        return [_black_bytes(Image.open(BytesIO(request.image)).size)]

    monkeypatch.setattr(get_image_provider(), "edit", tracked_edit)
    fake_planner(
        tool_calls(
            ("replace_region", {"layer_id": "base", "prompt": "改成黑色"}),
            ("rotate_layer", {"layer_id": "base", "angle": 15}),
        )
    )
    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    turn = await send(signed_in, sid, "把原图改黑再旋转15度")
    confirmed = (await signed_in.post(f"{url}/messages/{turn['id']}/confirm")).json()
    rid = uuid.UUID(confirmed["steps"][0]["run_id"])

    original_record = tools._record
    observed_revisions: list[int] = []

    async def record_then_crash(db, run, result):
        await original_record(db, run, result)
        if run.id == rid:
            observed_revisions.append((await signed_in.get(url)).json()["revision"])
            if len(observed_revisions) == 1:
                raise SimulatedCrash

    monkeypatch.setattr(tools, "_record", record_then_crash)
    with pytest.raises(SimulatedCrash):
        await run_tool({}, rid)

    # 崩溃当下：画布版本已升至 2，但 ToolRun 仍为 running，计划仍为 running
    async with SessionFactory() as db:
        crashed_run = await db.get(ToolRun, rid)
        assert crashed_run.status is RunStatus.RUNNING
        assert crashed_run.recorded_at is not None
    assert observed_revisions == [2]
    assert provider_calls == 1

    # 第一次重投：核实持久化回执安全收尾，不重跑图像模型或 _record，同时推进尾步 rotate_layer
    await run_tool({}, rid)
    # 第二次重投（重复投递）：完全幂等，无任何额外写入
    await run_tool({}, rid)

    assert provider_calls == 1
    assert observed_revisions == [2]  # 第一步未二次触发 _record；尾步 rotate_layer 走自己的 run_id
    after = (await signed_in.get(url)).json()
    assert after["revision"] == 3  # 1(初始) -> 2(改黑) -> 3(旋转15度)
    assert layers(after)["base"]["transform"]["rotation"] == 15
    final_turn = (await signed_in.get(f"{url}/messages")).json()[-1]
    assert final_turn["status"] == "succeeded"
    assert [s["status"] for s in final_turn["steps"]] == ["succeeded", "succeeded"]
    assert len(await _session_runs(sid)) == 2


async def test_redelivery_recovers_from_edit_history_even_without_recorded_at(
    signed_in, fake_planner, monkeypatch
):
    """边界 1b：兼容仅存在 EditHistory 写入回执（recorded_at 为空）的崩溃现场。"""
    provider_calls = 0

    async def tracked_edit(request, on_progress=None):
        nonlocal provider_calls
        provider_calls += 1
        return [_black_bytes(Image.open(BytesIO(request.image)).size)]

    monkeypatch.setattr(get_image_provider(), "edit", tracked_edit)
    fake_planner(tool_call("replace_region", {"layer_id": "base", "prompt": "改成黑色"}))
    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    turn = await send(signed_in, sid, "把原图改成黑色")
    rid = uuid.UUID(turn["steps"][0]["run_id"])

    original_record = tools._record

    async def record_then_crash(db, run, result):
        await original_record(db, run, result)
        raise SimulatedCrash

    monkeypatch.setattr(tools, "_record", record_then_crash)
    with pytest.raises(SimulatedCrash):
        await run_tool({}, rid)

    # 模拟旧记录/部分字段缺失：清空 recorded_at 与 run.result，仅保留 edit_history 中的持久化记录
    async with SessionFactory() as db:
        stalled = await db.get(ToolRun, rid)
        stalled.recorded_at = None
        stalled.result = {}
        await db.commit()

    monkeypatch.setattr(tools, "_record", original_record)
    await run_tool({}, rid)

    assert provider_calls == 1
    assert (await signed_in.get(url)).json()["revision"] == 2
    final_turn = (await signed_in.get(f"{url}/messages")).json()[-1]
    assert final_turn["status"] == "succeeded"
    async with SessionFactory() as db:
        recovered_run = await db.get(ToolRun, rid)
        assert recovered_run.status is RunStatus.SUCCEEDED
        assert recovered_run.result.get("document") is not None


async def test_redelivery_marks_undecidable_external_write_unknown(
    signed_in, fake_planner, monkeypatch
):
    """边界 1c：外部已调用、回执未落库时崩溃；重投报结果未知并收尾，禁止盲目重做或搁置。"""
    provider_calls = 0

    async def crash_after_external_call(request, on_progress=None):
        nonlocal provider_calls
        provider_calls += 1
        raise SimulatedCrash

    monkeypatch.setattr(get_image_provider(), "edit", crash_after_external_call)
    fake_planner(
        tool_calls(
            ("replace_region", {"layer_id": "base", "prompt": "改成黑色"}),
            ("rotate_layer", {"layer_id": "base", "angle": 20}),
        )
    )
    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    turn = await send(signed_in, sid, "把原图改黑再转20度")
    message = f"{url}/messages/{turn['id']}"
    confirmed = (await signed_in.post(f"{message}/confirm")).json()
    rid = uuid.UUID(confirmed["steps"][0]["run_id"])

    with pytest.raises(SimulatedCrash):
        await run_tool({}, rid)

    async with SessionFactory() as db:
        in_flight = await db.get(ToolRun, rid)
        assert in_flight.status is RunStatus.RUNNING
        assert in_flight.recorded_at is None
    assert provider_calls == 1

    # 重投后不得再次请求外部模型，也不得搁置在 running，必须落为结果未知并阻止人工重试
    await run_tool({}, rid)
    assert provider_calls == 1

    async with SessionFactory() as db:
        settled_run = await db.get(ToolRun, rid)
        assert settled_run.status is RunStatus.FAILED
        assert "结果未知" in (settled_run.error or "")
        assert settled_run.failure_kind is None

    final_turn = (await signed_in.get(f"{url}/messages")).json()[-1]
    assert final_turn["status"] == "failed"
    assert "结果未知" in (final_turn["error"] or "")
    assert [s["status"] for s in final_turn["steps"]] == ["failed", "canceled"]
    assert (await signed_in.post(f"{message}/retry")).status_code == 409
    assert (await signed_in.get(url)).json()["revision"] == 1


@pytest.mark.parametrize("crash_point", ["publish", "continue_plan"])
async def test_redelivery_compensates_succeeded_terminal_state_idempotently(
    signed_in, fake_planner, monkeypatch, crash_point
):
    """边界 2a：成功终态已提交，但事件发布或计划交付前崩溃；重投可补偿且重复投递无副作用。"""
    provider_calls = 0

    async def tracked_edit(request, on_progress=None):
        nonlocal provider_calls
        provider_calls += 1
        return [_black_bytes(Image.open(BytesIO(request.image)).size)]

    monkeypatch.setattr(get_image_provider(), "edit", tracked_edit)
    fake_planner(
        tool_calls(
            ("replace_region", {"layer_id": "base", "prompt": "改成黑色"}),
            ("flip_layer", {"layer_id": "base", "direction": "horizontal"}),
        )
    )
    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    turn = await send(signed_in, sid, "把原图改黑再水平翻转")
    confirmed = (await signed_in.post(f"{url}/messages/{turn['id']}/confirm")).json()
    rid = uuid.UUID(confirmed["steps"][0]["run_id"])

    real_publish = events.publish
    real_continue = agent.continue_plan
    published_terminal: list[str] = []
    crashed = False

    async def maybe_crash_publish(run_id, payload):
        nonlocal crashed
        if run_id == rid and payload["status"] == "succeeded":
            if crash_point == "publish" and not crashed:
                crashed = True
                raise SimulatedCrash
            published_terminal.append(payload["status"])
        await real_publish(run_id, payload)

    async def maybe_crash_continue(db, run, *, failure_kind=None):
        nonlocal crashed
        if crash_point == "continue_plan" and run.id == rid and not crashed:
            crashed = True
            raise SimulatedCrash
        await real_continue(db, run, failure_kind=failure_kind)

    monkeypatch.setattr(events, "publish", maybe_crash_publish)
    monkeypatch.setattr(agent, "continue_plan", maybe_crash_continue)

    with pytest.raises(SimulatedCrash):
        await run_tool({}, rid)

    # 此时 ToolRun 已是 succeeded，但 AgentRun 仍停留在 running，尾步翻转尚未执行
    async with SessionFactory() as db:
        assert (await db.get(ToolRun, rid)).status is RunStatus.SUCCEEDED
    mid_turn = (await signed_in.get(f"{url}/messages")).json()[-1]
    assert mid_turn["status"] == "running"
    assert (await signed_in.get(url)).json()["revision"] == 2

    # 第一次重投完成事件补偿与计划推进（执行尾步水平翻转）
    await run_tool({}, rid)
    # 第二次重投验证幂等（水平翻转不能被二次执行抵消回 +1！）
    await run_tool({}, rid)

    assert provider_calls == 1
    assert "succeeded" in published_terminal
    after = (await signed_in.get(url)).json()
    assert after["revision"] == 3
    assert layers(after)["base"]["transform"]["scale_x"] == -1
    final_turn = (await signed_in.get(f"{url}/messages")).json()[-1]
    assert final_turn["status"] == "succeeded"
    assert [s["status"] for s in final_turn["steps"]] == ["succeeded", "succeeded"]


async def test_redelivery_preserves_target_missing_failure_kind_for_auto_replan(
    signed_in, sequence_planner, monkeypatch
):
    """边界 2b：TARGET_MISSING 失败终态落库后交付前崩溃；重投保留错误类型并触发自动重规划。"""
    sid = (await open_session(signed_in, image=scene()))["id"]
    await apply(signed_in, sid, "split_layers")
    url = f"/api/sessions/{sid}"

    replace = ("replace_region", {"layer_id": "subject", "prompt": "改成黑色"})
    rotate = ("rotate_layer", {"layer_id": "subject", "angle": 10})
    planner = sequence_planner(
        tool_calls(replace, rotate),
        tool_calls(("split_layers", {}), replace),
    )
    turn = await send(signed_in, sid, "把主体改黑再转10度")
    message = f"{url}/messages/{turn['id']}"
    await signed_in.post(f"{url}/undo")
    confirmed = (await signed_in.post(f"{message}/confirm")).json()
    rid = uuid.UUID(confirmed["steps"][0]["run_id"])

    real_publish = events.publish
    crashed = False

    async def crash_on_failed_publish(run_id, payload):
        nonlocal crashed
        if run_id == rid and payload["status"] == "failed" and not crashed:
            crashed = True
            raise SimulatedCrash
        await real_publish(run_id, payload)

    monkeypatch.setattr(events, "publish", crash_on_failed_publish)
    with pytest.raises(SimulatedCrash):
        await run_tool({}, rid)

    async with SessionFactory() as db:
        failed_run = await db.get(ToolRun, rid)
        assert failed_run.status is RunStatus.FAILED
        assert failed_run.failure_kind == "target_missing"
    assert (await signed_in.get(f"{url}/messages")).json()[-1]["status"] == "running"

    # 重投后必须带着持久化的 target_missing 推进 _reflect 自动重规划并补回尾步 rotate_layer
    await run_tool({}, rid)
    revised = (await signed_in.get(f"{url}/messages")).json()[-1]
    assert revised["status"] == "queued"
    assert [s["tool"] for s in revised["steps"]] == [
        "split_layers",
        "replace_region",
        "rotate_layer",
    ]
    assert len(planner.calls) == 2

    # 重复重投旧失败 run 不得破坏待确认的修订计划
    await run_tool({}, rid)
    assert (await signed_in.get(f"{url}/messages")).json()[-1] == revised

    assert (await signed_in.post(f"{message}/confirm")).status_code == 200
    settled = await settle(signed_in, sid)
    assert settled["status"] == "succeeded"
    after = (await signed_in.get(url)).json()
    assert layers(after)["subject"]["transform"]["rotation"] == 10


async def test_redelivery_preserves_infra_failure_kind_for_manual_retry(
    signed_in, fake_planner, monkeypatch
):
    """边界 2c：INFRA 失败终态落库后中断；重投交付保留 INFRA 分类，用户手动重试可放行。"""
    should_fail = True

    async def flaky_edit(request, on_progress=None):
        if should_fail:
            raise ProviderError("上游服务超时")
        return [_black_bytes(Image.open(BytesIO(request.image)).size)]

    monkeypatch.setattr(get_image_provider(), "edit", flaky_edit)
    fake_planner(tool_call("replace_region", {"layer_id": "base", "prompt": "改成黑色"}))
    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    turn = await send(signed_in, sid, "把底图改成黑色")
    message = f"{url}/messages/{turn['id']}"
    rid = uuid.UUID(turn["steps"][0]["run_id"])

    real_publish = events.publish
    crashed = False

    async def crash_on_failed_publish(run_id, payload):
        nonlocal crashed
        if run_id == rid and payload["status"] == "failed" and not crashed:
            crashed = True
            raise SimulatedCrash
        await real_publish(run_id, payload)

    monkeypatch.setattr(events, "publish", crash_on_failed_publish)
    with pytest.raises(SimulatedCrash):
        await run_tool({}, rid)

    await run_tool({}, rid)
    failed_turn = (await signed_in.get(f"{url}/messages")).json()[-1]
    assert failed_turn["status"] == "failed"

    should_fail = False
    retry_resp = await signed_in.post(f"{message}/retry")
    assert retry_resp.status_code == 200
    retried = retry_resp.json()
    new_rid = uuid.UUID(retried["steps"][0]["run_id"])
    assert new_rid != rid
    await run_tool({}, new_rid)
    assert (await signed_in.get(f"{url}/messages")).json()[-1]["status"] == "succeeded"


async def test_cancel_during_sync_step_via_event_barrier_stops_tail_step(
    signed_in, fake_planner, monkeypatch
):
    """边界 3a：事件屏障在同步旋转期间并发发起取消；已领取旋转完成，尾步翻转绝不派发。"""
    fake_planner(
        tool_calls(
            ("rotate_layer", {"layer_id": "base", "angle": 12}),
            ("flip_layer", {"layer_id": "base", "direction": "horizontal"}),
        )
    )
    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    turn = await send(signed_in, sid, "先转12度再水平翻转")
    message = f"{url}/messages/{turn['id']}"

    step1_claimed = asyncio.Event()
    allow_step1_finish = asyncio.Event()
    started_tools: list[str] = []
    real_start = runs.start

    async def barrier_start(db, run):
        await real_start(db, run)
        started_tools.append(run.tool)
        if len(started_tools) == 1:
            step1_claimed.set()
            await allow_step1_finish.wait()

    monkeypatch.setattr(runs, "start", barrier_start)

    confirm_task = asyncio.create_task(signed_in.post(f"{message}/confirm"))
    await asyncio.wait_for(step1_claimed.wait(), timeout=5)

    cancel_resp = await asyncio.wait_for(signed_in.post(f"{message}/cancel"), timeout=5)
    assert cancel_resp.status_code == 200
    assert [s["status"] for s in cancel_resp.json()["steps"]] == ["running", "canceled"]

    allow_step1_finish.set()
    confirm_resp = await asyncio.wait_for(confirm_task, timeout=5)
    assert confirm_resp.status_code == 200

    assert started_tools == ["rotate_layer"]
    final_turn = (await signed_in.get(f"{url}/messages")).json()[-1]
    assert final_turn["status"] == "canceled"
    assert [s["status"] for s in final_turn["steps"]] == ["succeeded", "canceled"]
    transform = layers((await signed_in.get(url)).json())["base"]["transform"]
    assert transform["rotation"] == 12
    assert transform["scale_x"] == 1.0
    assert len(await _session_runs(sid)) == 1


async def test_cancel_during_replan_llm_call_neither_blocks_on_db_lock_nor_gets_overwritten(
    signed_in, monkeypatch
):
    """边界 3b：重规划模型挂起期间验证未持有 AgentRun 行锁，且并发取消不会被新计划覆盖。"""
    sid = (await open_session(signed_in, image=scene()))["id"]
    await apply(signed_in, sid, "split_layers")
    url = f"/api/sessions/{sid}"

    replace = ("replace_region", {"layer_id": "subject", "prompt": "改成黑色"})
    in_revise_llm = asyncio.Event()
    release_revise_llm = asyncio.Event()

    class BarrierSequencePlanner:
        def __init__(self, responses):
            self._responses = list(responses)
            self.calls = 0

        def bind_tools(self, _tools):
            return self

        async def ainvoke(self, _messages):
            idx = self.calls
            self.calls += 1
            if idx == 1:
                in_revise_llm.set()
                await release_revise_llm.wait()
            return self._responses[idx]

    planner = BarrierSequencePlanner(
        [
            tool_call(*replace),
            tool_calls(("split_layers", {}), replace),
        ]
    )
    monkeypatch.setattr("app.agent.graph.planner", lambda: planner)

    turn = await send(signed_in, sid, "把主体改黑")
    message = f"{url}/messages/{turn['id']}"
    rid = uuid.UUID(turn["steps"][0]["run_id"])
    await signed_in.post(f"{url}/undo")

    worker_task = asyncio.create_task(run_tool({}, rid))
    await asyncio.wait_for(in_revise_llm.wait(), timeout=5)

    # 1. 数据库级验证：模型调用挂起期间，AgentRun 行并未被 FOR UPDATE 锁住（NOWAIT 立即返回）
    async with SessionFactory() as probe_db:
        locked = await probe_db.scalar(
            select(AgentRun)
            .where(AgentRun.id == uuid.UUID(turn["id"]))
            .with_for_update(nowait=True)
        )
        assert locked is not None
        await probe_db.rollback()

    # 2. 用户在模型重规划期间发起取消，立即成功返回
    cancel_resp = await asyncio.wait_for(signed_in.post(f"{message}/cancel"), timeout=5)
    assert cancel_resp.status_code == 200

    # 3. 放行模型返回合法修订方案，_reflect 重读最新 AgentRun 后不得覆盖用户的取消
    release_revise_llm.set()
    await asyncio.wait_for(worker_task, timeout=5)

    final_turn = (await signed_in.get(f"{url}/messages")).json()[-1]
    assert final_turn["status"] == "canceled"
    assert [s["tool"] for s in final_turn["steps"]] == ["replace_region"]


async def test_concurrent_workers_claiming_same_run_execute_once_without_holding_db_locks(
    signed_in, fake_planner, monkeypatch
):
    """并发屏障 1：两 worker 并发领取同一 run_id 仅执行一次，且慢工具期间不持有数据库行锁。"""
    in_slow_provider = asyncio.Event()
    release_slow_provider = asyncio.Event()
    provider_calls = 0

    async def slow_edit(request, on_progress=None):
        nonlocal provider_calls
        provider_calls += 1
        in_slow_provider.set()
        await release_slow_provider.wait()
        return [_black_bytes(Image.open(BytesIO(request.image)).size)]

    monkeypatch.setattr(get_image_provider(), "edit", slow_edit)
    fake_planner(tool_call("replace_region", {"layer_id": "base", "prompt": "改成黑色"}))
    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    turn = await send(signed_in, sid, "把原图改成黑色")
    rid = uuid.UUID(turn["steps"][0]["run_id"])

    worker1 = asyncio.create_task(run_tool({}, rid))
    await asyncio.wait_for(in_slow_provider.wait(), timeout=5)

    # 数据库级实测：慢工具调用期间 ToolRun、EditSession、AgentRun 均无任何未释放行锁
    async with SessionFactory() as probe_db:
        assert (
            await probe_db.scalar(
                select(ToolRun).where(ToolRun.id == rid).with_for_update(nowait=True)
            )
            is not None
        )
        assert (
            await probe_db.scalar(
                select(EditSession)
                .where(EditSession.id == uuid.UUID(sid))
                .with_for_update(nowait=True)
            )
            is not None
        )
        assert (
            await probe_db.scalar(
                select(AgentRun)
                .where(AgentRun.id == uuid.UUID(turn["id"]))
                .with_for_update(nowait=True)
            )
            is not None
        )
        await probe_db.rollback()

    # 第二个 worker 在 worker1 在途期间并发投递：必须立即识别在途租约并退出，不二次扣费也不误标失败
    await asyncio.wait_for(run_tool({}, rid), timeout=5)
    assert provider_calls == 1
    async with SessionFactory() as db:
        assert (await db.get(ToolRun, rid)).status is RunStatus.RUNNING

    release_slow_provider.set()
    await asyncio.wait_for(worker1, timeout=5)

    assert provider_calls == 1
    after = (await signed_in.get(url)).json()
    assert after["revision"] == 2
    final_turn = (await signed_in.get(f"{url}/messages")).json()[-1]
    assert final_turn["status"] == "succeeded"
    async with SessionFactory() as db:
        finished_run = await db.get(ToolRun, rid)
        assert finished_run.status is RunStatus.SUCCEEDED
        assert finished_run.retries == 1


async def test_concurrent_duplicate_callbacks_advance_next_step_only_once(
    signed_in, fake_planner, monkeypatch
):
    """并发屏障 2：同一终态被两次并发回调投递进 continue_plan，下一步旋转只能执行一次。"""
    fake_planner(
        tool_calls(
            ("replace_region", {"layer_id": "base", "prompt": "改成黑色"}),
            ("rotate_layer", {"layer_id": "base", "angle": 15}),
        )
    )
    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    turn = await send(signed_in, sid, "把原图改黑再转15度")
    confirmed = (await signed_in.post(f"{url}/messages/{turn['id']}/confirm")).json()
    rid = uuid.UUID(confirmed["steps"][0]["run_id"])

    # 先让第一步只完成 ToolRun 终态，拦截首次 continue_plan
    monkeypatch.setattr(agent, "continue_plan", _noop_continue)
    await run_tool({}, rid)
    monkeypatch.undo()

    # 两个独立数据库会话在确定性起跑门后同时并发调用 continue_plan
    ready_count = 0
    both_ready = asyncio.Event()

    async def deliver_once():
        nonlocal ready_count
        async with SessionFactory() as db:
            run = await db.get(ToolRun, rid)
            ready_count += 1
            if ready_count == 2:
                both_ready.set()
            await both_ready.wait()
            await agent.continue_plan(db, run)

    await asyncio.wait_for(asyncio.gather(deliver_once(), deliver_once()), timeout=5)

    after = (await signed_in.get(url)).json()
    assert layers(after)["base"]["transform"]["rotation"] == 15  # 若重复推进会变成 30
    assert after["revision"] == 3
    final_turn = (await signed_in.get(f"{url}/messages")).json()[-1]
    assert final_turn["status"] == "succeeded"
    assert len(await _session_runs(sid)) == 2


async def test_cancel_before_claim_stops_queued_worker_from_executing(
    signed_in, fake_planner, monkeypatch
):
    """队列任务尚未被 worker 领取前被取消：取消原子落库，随后到达的 worker 不得再执行或扣费。"""
    provider_calls = 0

    async def tracked_edit(request, on_progress=None):
        nonlocal provider_calls
        provider_calls += 1
        return [_black_bytes(Image.open(BytesIO(request.image)).size)]

    monkeypatch.setattr(get_image_provider(), "edit", tracked_edit)
    fake_planner(tool_call("replace_region", {"layer_id": "base", "prompt": "改成黑色"}))
    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    turn = await send(signed_in, sid, "把原图改成黑色")
    rid = uuid.UUID(turn["steps"][0]["run_id"])

    canceled = (await signed_in.post(f"{url}/messages/{turn['id']}/cancel")).json()
    assert canceled["status"] == "canceled"
    assert [s["status"] for s in canceled["steps"]] == ["canceled"]

    # 取消返回后队列才把该 run_id 投递给 worker：必须识别 canceled 终态，0 次外部调用，画布不变
    await run_tool({}, rid)
    assert provider_calls == 0
    assert (await signed_in.get(url)).json()["revision"] == 1
    async with SessionFactory() as db:
        run = await db.get(ToolRun, rid)
        assert run.status is RunStatus.CANCELED
        assert run.retries == 0


async def test_sessionless_generation_redelivery_after_and_before_record(signed_in, monkeypatch):
    """无会话文生图：_record 后中断可核验回执收尾；_record 前中断报结果未知不二次扣费。"""
    generate_calls = 0

    async def tracked_generate(request, on_progress=None):
        nonlocal generate_calls
        generate_calls += 1
        return [_black_bytes((request.width, request.height))]

    monkeypatch.setattr(get_image_provider(), "generate", tracked_generate)

    # 1) _record 已提交后中断 -> 重投直接凭 recorded_at 核实并成功收尾
    resp = await signed_in.post("/api/generations", json=PROMPT)
    assert resp.status_code == 202
    rid1 = uuid.UUID(resp.json()["id"])

    original_record = tools._record
    crashed_once = False

    async def record_then_crash(db, run, result):
        nonlocal crashed_once
        await original_record(db, run, result)
        if run.id == rid1 and not crashed_once:
            crashed_once = True
            raise SimulatedCrash

    monkeypatch.setattr(tools, "_record", record_then_crash)
    with pytest.raises(SimulatedCrash):
        await run_tool({}, rid1)
    assert generate_calls == 1

    await run_tool({}, rid1)
    assert generate_calls == 1
    run1 = (await signed_in.get(f"/api/runs/{rid1}")).json()
    assert run1["status"] == "succeeded"
    assert len(run1["candidates"]) == 1

    # 2) generate 外部调用中崩溃（_record 未落库）-> 重投明确报结果未知，绝不二次调用 generate
    monkeypatch.setattr(tools, "_record", original_record)

    async def crash_generate(request, on_progress=None):
        nonlocal generate_calls
        generate_calls += 1
        raise SimulatedCrash

    monkeypatch.setattr(get_image_provider(), "generate", crash_generate)
    resp2 = await signed_in.post("/api/generations", json=PROMPT)
    assert resp2.status_code == 202
    rid2 = uuid.UUID(resp2.json()["id"])
    with pytest.raises(SimulatedCrash):
        await run_tool({}, rid2)
    assert generate_calls == 2

    await run_tool({}, rid2)
    assert generate_calls == 2
    run2 = (await signed_in.get(f"/api/runs/{rid2}")).json()
    assert run2["status"] == "failed"
    assert "结果未知" in (run2["error"] or "")


async def test_two_workers_racing_from_same_barrier_claim_and_execute_once(
    signed_in, fake_planner, monkeypatch
):
    """并发屏障 3：两 worker 在同一事件起跑门后同时争抢同一 QUEUED run_id，仅执行一次。"""
    provider_calls = 0

    async def tracked_edit(request, on_progress=None):
        nonlocal provider_calls
        provider_calls += 1
        return [_black_bytes(Image.open(BytesIO(request.image)).size)]

    monkeypatch.setattr(get_image_provider(), "edit", tracked_edit)
    fake_planner(tool_call("replace_region", {"layer_id": "base", "prompt": "改成黑色"}))
    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    turn = await send(signed_in, sid, "把原图改成黑色")
    rid = uuid.UUID(turn["steps"][0]["run_id"])

    arrived = 0
    go = asyncio.Event()

    async def racer():
        nonlocal arrived
        arrived += 1
        if arrived == 2:
            go.set()
        await go.wait()
        await run_tool({}, rid)

    await asyncio.wait_for(asyncio.gather(racer(), racer()), timeout=5)

    assert provider_calls == 1
    assert (await signed_in.get(url)).json()["revision"] == 2
    final_turn = (await signed_in.get(f"{url}/messages")).json()[-1]
    assert final_turn["status"] == "succeeded"
    async with SessionFactory() as db:
        finished = await db.get(ToolRun, rid)
        assert finished.status is RunStatus.SUCCEEDED
        assert finished.retries == 1


async def _noop_continue(_session, _run, *, failure_kind=None):
    return None
