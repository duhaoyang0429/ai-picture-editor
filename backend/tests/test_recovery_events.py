"""重规划后的迟到回调和手动重试，经过真实 HTTP、worker 和持久化记录。"""

import uuid

import pytest
from langchain_core.messages import AIMessage
from sqlalchemy import select

from app.db import SessionFactory
from app.models import ToolRun
from app.models.tool_run import RunStatus
from app.services import agent, runs, tools
from app.tasks.tools import run_tool
from app.tools.context import FailureKind
from tests import test_agent
from tests.canvas import apply, invoke, layers, scene, settle
from tests.test_agent import PROMPT, send, tool_call, tool_calls
from tests.test_sessions import open_session

signed_in = test_agent.signed_in
sequence_planner = test_agent.sequence_planner
REPLACE = ("replace_region", {"layer_id": "subject", "prompt": "改成黑色"})


async def _run_ids(session_id: str) -> set[uuid.UUID]:
    async with SessionFactory() as db:
        query = select(ToolRun.id).where(ToolRun.session_id == uuid.UUID(session_id))
        return set(await db.scalars(query))


@pytest.fixture
async def split_session(signed_in):
    session_id = (await open_session(signed_in, image=scene()))["id"]
    await apply(signed_in, session_id, "split_layers")
    return session_id


async def test_old_callbacks_cannot_confirm_or_cancel_revision(
    signed_in, sequence_planner, split_session
):
    planner = sequence_planner(
        tool_calls(("generate_image", PROMPT), REPLACE),
        tool_calls(("split_layers", {}), REPLACE),
    )
    url = f"/api/sessions/{split_session}"
    turn = await send(signed_in, split_session, "先生成参考图，再把主体改黑")
    started = (await signed_in.post(f"{url}/messages/{turn['id']}/confirm")).json()
    prefix = uuid.UUID(started["steps"][0]["run_id"])
    await run_tool({}, prefix)
    active = (await signed_in.get(f"{url}/messages")).json()[-1]
    failed = uuid.UUID(active["steps"][1]["run_id"])
    # 撤销生成记录和拆层，在异步工具真正执行时触发缺层。
    for _ in range(2):
        assert (await signed_in.post(f"{url}/undo")).status_code == 200
    await run_tool({}, failed)
    pending = (await signed_in.get(f"{url}/messages")).json()[-1]
    assert pending["status"] == "queued"
    assert [s["status"] for s in pending["steps"]] == ["succeeded", "pending", "pending"]
    previous = await _run_ids(split_session)

    for run_id, kind in [(prefix, None), (failed, FailureKind.TARGET_MISSING)]:
        async with SessionFactory() as db:
            run = await db.get(ToolRun, run_id)
            await agent.continue_plan(db, run, failure_kind=kind)
        assert (await signed_in.get(f"{url}/messages")).json()[-1] == pending
        assert await _run_ids(split_session) == previous
    assert len(planner.calls) == 2


@pytest.mark.parametrize(("action", "terminal"), [("confirm", "succeeded"), ("cancel", "canceled")])
async def test_retry_cannot_revive_replaced_flip(
    signed_in, sequence_planner, split_session, action, terminal
):
    flip = ("flip_layer", {"direction": "horizontal", "layer_id": "subject"})
    rotate = ("rotate_layer", {"angle": 10, "layer_id": "subject"})
    planner = sequence_planner(
        tool_calls(flip, rotate), tool_calls(("split_layers", {}), flip, rotate)
    )
    url = f"/api/sessions/{split_session}"
    turn = await send(signed_in, split_session, "把主体水平翻转再转10度")
    message = f"{url}/messages/{turn['id']}"
    await signed_in.post(f"{url}/undo")
    revised = (await signed_in.post(f"{message}/confirm")).json()
    assert revised["status"] == "queued"
    assert (await signed_in.post(f"{message}/{action}")).status_code == 200
    assert (await settle(signed_in, split_session))["status"] == terminal
    if action == "cancel":
        # 恢复目标，排除仅因图层不存在而被拦截。
        assert (await signed_in.post(f"{url}/redo")).status_code == 200
    before = (await signed_in.get(url)).json()
    transform = layers(before)["subject"]["transform"]
    assert transform["scale_x"] == (-1 if action == "confirm" else 1)
    assert transform["rotation"] == (10 if action == "confirm" else 0)
    previous = await _run_ids(split_session)
    assert (await signed_in.post(f"{message}/retry")).status_code == 409
    assert await _run_ids(split_session) == previous
    assert (await signed_in.get(url)).json()["document"] == before["document"]
    assert (await signed_in.get(f"{url}/messages")).json()[-1]["status"] == terminal
    assert len(planner.calls) == 2


@pytest.fixture
async def missing_subject(signed_in, sequence_planner, split_session):
    planner = sequence_planner(
        tool_calls(REPLACE, ("rotate_layer", {"layer_id": "subject", "angle": 10})),
        AIMessage(content="请先恢复主体图层。"),
    )
    url = f"/api/sessions/{split_session}"
    turn = await send(signed_in, split_session, "把主体改黑后旋转10度")
    await signed_in.post(f"{url}/undo")
    assert (await signed_in.post(f"{url}/messages/{turn['id']}/confirm")).status_code == 200
    failed = await settle(signed_in, split_session)
    assert failed["status"] == "failed"
    assert [step["status"] for step in failed["steps"]] == ["failed", "canceled"]
    assert len(planner.calls) == 2
    return failed, planner


async def test_retry_requires_target_restoration(signed_in, split_session, missing_subject):
    failed, planner = missing_subject
    url = f"/api/sessions/{split_session}"
    retry = f"{url}/messages/{failed['id']}/retry"
    for change in (False, True):
        if change:
            await invoke(signed_in, split_session, "rotate_layer", {"angle": 5})
        previous = await _run_ids(split_session)
        assert (await signed_in.post(retry)).status_code == 409
        assert await _run_ids(split_session) == previous

    restored = await apply(signed_in, split_session, "split_layers")
    previous = await _run_ids(split_session)
    assert (await signed_in.post(retry)).status_code == 200
    finished = await settle(signed_in, split_session)
    assert finished["status"] == "succeeded"
    assert [s["tool"] for s in finished["steps"]] == ["replace_region", "rotate_layer"]
    new_runs = await _run_ids(split_session) - previous
    assert len(new_runs) == 2
    assert new_runs == {uuid.UUID(step["run_id"]) for step in finished["steps"]}
    after = (await signed_in.get(url)).json()
    assert layers(after)["subject"]["asset_id"] != layers(restored)["subject"]["asset_id"]
    assert layers(after)["subject"]["transform"]["rotation"] == 10
    assert layers(after)["background"] == layers(restored)["background"]
    assert len(planner.calls) == 2


@pytest.mark.parametrize("evidence", ["result", "status"])
async def test_retry_checks_persisted_run(signed_in, split_session, missing_subject, evidence):
    failed, planner = missing_subject
    url = f"/api/sessions/{split_session}"
    restored = (await signed_in.post(f"{url}/redo")).json()
    assert "subject" in layers(restored)
    # 仅改变 ToolRun，模拟画布写入或任务结束后，失败步骤记录尚未校正。
    async with SessionFactory() as db:
        run = await db.get(ToolRun, uuid.UUID(failed["steps"][0]["run_id"]))
        if evidence == "result":
            run.result = {"document": restored["document"]}
        else:
            run.status = RunStatus.SUCCEEDED
        await db.commit()
    previous = await _run_ids(split_session)
    assert (await signed_in.post(f"{url}/messages/{failed['id']}/retry")).status_code == 409
    assert await _run_ids(split_session) == previous
    assert (await signed_in.get(url)).json()["revision"] == restored["revision"]
    assert len(planner.calls) == 2


async def test_confirm_stops_if_recovery_canvas_changed(signed_in, sequence_planner, split_session):
    planner = sequence_planner(tool_call(*REPLACE), tool_calls(("split_layers", {}), REPLACE))
    url = f"/api/sessions/{split_session}"
    turn = await send(signed_in, split_session, "把主体改黑")
    await signed_in.post(f"{url}/undo")
    assert (await settle(signed_in, split_session))["status"] == "queued"

    changed = await invoke(signed_in, split_session, "rotate_layer", {"angle": 15})
    previous = await _run_ids(split_session)
    stopped = (await signed_in.post(f"{url}/messages/{turn['id']}/confirm")).json()
    assert stopped["status"] == "failed"
    assert "画布已变化" in stopped["error"]
    assert await _run_ids(split_session) == previous
    assert (await signed_in.get(url)).json()["document"] == changed["session"]["document"]
    assert len(planner.calls) == 2


async def test_cancel_after_worker_claim_blocks_replan(
    signed_in, sequence_planner, split_session, monkeypatch
):
    planner = sequence_planner(tool_call(*REPLACE), tool_calls(("split_layers", {}), REPLACE))
    url = f"/api/sessions/{split_session}"
    turn = await send(signed_in, split_session, "把主体改黑")
    before = (await signed_in.post(f"{url}/undo")).json()
    previous = await _run_ids(split_session)
    start = runs.start

    async def start_then_cancel(session, run):
        await start(session, run)
        await signed_in.post(f"{url}/messages/{turn['id']}/cancel")

    monkeypatch.setattr(runs, "start", start_then_cancel)
    run_id = turn["steps"][0]["run_id"]
    await run_tool({}, uuid.UUID(run_id))
    run = (await signed_in.get(f"/api/runs/{run_id}")).json()
    assert run["status"] == "failed" and "图层不存在" in run["error"]
    finished = (await signed_in.get(f"{url}/messages")).json()[-1]
    assert finished["status"] == "canceled"
    assert await _run_ids(split_session) == previous
    assert (await signed_in.get(url)).json()["document"] == before["document"]
    assert len(planner.calls) == 1


async def test_retry_blocked_after_committed_edit_loses_ack(
    signed_in, sequence_planner, monkeypatch
):
    planner = sequence_planner(tool_call("flip_layer", {"direction": "horizontal"}))
    before = await open_session(signed_in, image=scene())
    url = f"/api/sessions/{before['id']}"
    record = tools._record

    async def record_then_fail(session, run, result):
        await record(session, run, result)
        raise RuntimeError("写入后未收到确认")

    monkeypatch.setattr(tools, "_record", record_then_fail)
    failed = await send(signed_in, before["id"], "水平翻转底图")
    assert failed["status"] == "failed" and "结果未知" in failed["error"]
    previous = await _run_ids(before["id"])
    assert len(previous) == 1
    assert (await signed_in.post(f"{url}/messages/{failed['id']}/retry")).status_code == 409
    assert await _run_ids(before["id"]) == previous
    after = (await signed_in.get(url)).json()
    assert after["revision"] == before["revision"] + 1
    assert layers(after)["base"]["transform"]["scale_x"] == -1
    assert len(planner.calls) == 1


@pytest.mark.parametrize(
    "revision",
    [
        [
            ("split_layers", {}),
            ("flip_layer", {"layer_id": "background", "direction": "horizontal"}),
        ],
        [("split_layers", {}), ("flip_layer", {"layer_id": "仍不存在", "direction": "horizontal"})],
        [
            ("split_layers", {}),
            ("flip_layer", {"layer_id": "subject", "direction": "horizontal"}),
            ("rotate_layer", {"layer_id": "subject", "angle": 90}),
        ],
        [
            ("promote_object_to_layer", {}),
            ("flip_layer", {"layer_id": "subject", "direction": "horizontal"}),
        ],
    ],
)
async def test_conflicting_revision_rejected_before_split(
    signed_in, split_session, sequence_planner, revision
):
    planner = sequence_planner(
        tool_calls(
            ("flip_layer", {"layer_id": "subject", "direction": "horizontal"}),
            ("rotate_layer", {"layer_id": "subject", "angle": 10}),
        ),
        tool_calls(*revision),
    )
    url = f"/api/sessions/{split_session}"
    turn = await send(signed_in, split_session, "主体水平翻转再转10度")
    before = (await signed_in.post(url + "/undo")).json()
    previous = await _run_ids(split_session)
    stopped = (await signed_in.post(f"{url}/messages/{turn['id']}/confirm")).json()
    assert stopped["status"] == "failed"
    assert [s["status"] for s in stopped["steps"]] == ["failed", "canceled"]
    assert await _run_ids(split_session) - previous == {uuid.UUID(stopped["steps"][0]["run_id"])}
    assert (await signed_in.get(url)).json()["document"] == before["document"]
    assert len(planner.calls) == 2


async def test_fast_worker_completion_is_not_overwritten(signed_in, sequence_planner, monkeypatch):
    async def immediate_worker(task, run_id):
        await run_tool({}, run_id)

    monkeypatch.setattr(tools, "enqueue", immediate_worker)
    sequence_planner(
        tool_calls(("split_layers", {}), ("rotate_layer", {"layer_id": "subject", "angle": 15}))
    )
    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    turn = await send(signed_in, sid, "拆层再把主体转15度")
    confirmed = (await signed_in.post(f"{url}/messages/{turn['id']}/confirm")).json()
    assert confirmed["status"] == "succeeded"
    assert len(await _run_ids(sid)) == 2
    assert layers((await signed_in.get(url)).json())["subject"]["transform"]["rotation"] == 15


async def test_runtime_alias_restores_approved_direction_and_tail(signed_in, sequence_planner):
    # 拆层后的动态目标会推迟到执行期解析。普通工具无法识别“主体层”这个后缀。
    planner = sequence_planner(
        tool_calls(
            ("split_layers", {}),
            ("flip_layer", {"layer_id": "主体层", "direction": "horizontal"}),
            ("rotate_layer", {"layer_id": "subject", "angle": 20}),
        ),
        tool_call("flip_layer", {"layer_id": "subject", "direction": "vertical"}),
    )
    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    turn = await send(signed_in, sid, "拆层后把主体层水平翻转再旋转20度")
    confirm = f"{url}/messages/{turn['id']}/confirm"
    await signed_in.post(confirm)
    pending = await settle(signed_in, sid)
    assert pending["status"] == "queued"
    assert [s["label"] for s in pending["steps"]] == ["拆层", "水平翻转", "旋转"]
    assert (await signed_in.post(confirm)).json()["status"] == "succeeded"
    after = (await signed_in.get(url)).json()
    transform = layers(after)["subject"]["transform"]
    assert (transform["scale_x"], transform["scale_y"], transform["rotation"]) == (-1, 1, 20)
    assert len(await _run_ids(sid)) == 4 and len(planner.calls) == 2


async def test_completion_still_respects_step_budget(signed_in, split_session, sequence_planner):
    flip = ("flip_layer", {"layer_id": "subject", "direction": "horizontal"})
    rest = [("rotate_layer", {"layer_id": "subject", "angle": i}) for i in range(1, 8)]
    planner = sequence_planner(tool_calls(flip, *rest), tool_calls(("split_layers", {}), flip))
    turn = await send(signed_in, split_session, "水平翻转主体再依次转1到7度")
    url = f"/api/sessions/{split_session}"
    await signed_in.post(url + "/undo")
    previous = await _run_ids(split_session)
    stopped = (await signed_in.post(f"{url}/messages/{turn['id']}/confirm")).json()
    assert stopped["status"] == "failed" and "超过 8 步" in stopped["error"]
    assert len(await _run_ids(split_session) - previous) == 1
    assert len(planner.calls) == 2
