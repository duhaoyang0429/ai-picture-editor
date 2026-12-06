import uuid
from io import BytesIO

import httpx
import pytest
from langchain_core.messages import AIMessage
from PIL import Image, ImageFilter
from sqlalchemy import delete

from app import storage
from app.agent import graph
from app.agent.llm import planner
from app.config import get_settings
from app.db import SessionFactory
from app.edits.mask import to_luma
from app.models import Asset
from app.providers import ProviderError, get_image_provider
from app.tasks.tools import run_tool
from tests.canvas import apply, error_of, layers, scene, select, settle
from tests.test_sessions import open_session

PROMPT = {"prompt": "浅木色桌面上的白色马克杯", "ratio": "1:1", "count": 2}


class FakePlanner:
    def __init__(self, message: AIMessage) -> None:
        self._message = message

    async def ainvoke(self, messages):
        self.messages = messages
        return self._message


class SequencePlanner:
    def __init__(self, messages: list[AIMessage]) -> None:
        self._messages = messages
        self.calls: list[list] = []

    async def ainvoke(self, messages):
        self.calls.append(messages)
        index = min(len(self.calls) - 1, len(self._messages) - 1)
        return self._messages[index]


@pytest.fixture
def fake_planner(monkeypatch):
    def install(message: AIMessage) -> FakePlanner:
        fake = FakePlanner(message)
        monkeypatch.setattr(graph, "planner", lambda: fake)
        return fake

    return install


@pytest.fixture
def sequence_planner(monkeypatch):
    def install(*messages: AIMessage) -> SequencePlanner:
        fake = SequencePlanner(list(messages))
        monkeypatch.setattr(graph, "planner", lambda: fake)
        return fake

    return install


def tool_call(name: str, args: dict) -> AIMessage:
    return tool_calls((name, args))


def tool_calls(*pairs: tuple[str, dict]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": args, "id": f"call_{index}"}
            for index, (name, args) in enumerate(pairs, start=1)
        ],
    )


@pytest.fixture
async def signed_in(client: httpx.AsyncClient, credentials):
    await client.post("/api/auth/register", json=credentials)
    return client


async def send(client: httpx.AsyncClient, session_id: str, text: str) -> dict:
    response = await client.post(f"/api/sessions/{session_id}/messages", json={"text": text})
    assert response.status_code == 201, response.text
    return response.json()


async def test_tool_call_is_planned_and_dispatched(signed_in: httpx.AsyncClient, fake_planner):
    fake_planner(tool_call("generate_image", PROMPT))
    session_id = (await open_session(signed_in))["id"]

    turn = await send(signed_in, session_id, "换一张白底马克杯")

    assert turn["status"] == "running"
    assert [step["tool"] for step in turn["steps"]] == ["generate_image"]
    assert turn["steps"][0]["label"] == "生成图片"
    assert turn["steps"][0]["run_id"]
    assert "没太理解" not in turn["reply"]
    assert "生成图片" in turn["reply"]


async def test_marketing_tool_is_planned_and_dispatched(signed_in: httpx.AsyncClient, fake_planner):
    fake_planner(tool_call("generate_marketing", {"kind": "product"}))
    session_id = (await open_session(signed_in))["id"]

    turn = await send(signed_in, session_id, "出一张商品主图")

    assert turn["status"] == "running"
    assert [step["tool"] for step in turn["steps"]] == ["generate_marketing"]
    assert turn["steps"][0]["label"] == "营销图"
    assert "营销图" in turn["reply"]


async def test_plain_answer_dispatches_nothing(signed_in: httpx.AsyncClient, fake_planner):
    fake_planner(AIMessage(content="现有工具做不到这个。"))
    session_id = (await open_session(signed_in))["id"]

    turn = await send(signed_in, session_id, "帮我写一首诗")

    assert turn["steps"] == []
    assert turn["reply"] == "现有工具做不到这个。"


async def test_long_refusal_keeps_only_the_first_sentence(
    signed_in: httpx.AsyncClient, fake_planner
):
    fake_planner(
        AIMessage(
            content="选区不一定包含老鼠。"
            "replace_region 需要完整提示词，adjust_image 也不能局部改色。"
        )
    )
    session_id = (await open_session(signed_in))["id"]

    turn = await send(signed_in, session_id, "老鼠换成红色")

    assert turn["steps"] == []
    assert turn["reply"] == "选区不一定包含老鼠。"
    assert "replace_region" not in turn["reply"]


def test_spoken_ignores_fallback_when_plan_exists():
    from app.agent.graph import _FALLBACK_REPLY, spoken

    assert "没太理解" not in spoken("", [{"tool": "flip_layer"}])
    assert spoken(_FALLBACK_REPLY, [{"tool": "flip_layer"}, {"tool": "rotate_layer"}]).startswith(
        "将按以下步骤执行"
    )


async def test_canvas_facts_are_given_to_the_planner(signed_in: httpx.AsyncClient, fake_planner):
    fake = fake_planner(AIMessage(content="好的。"))
    session_id = (await open_session(signed_in))["id"]

    await send(signed_in, session_id, "看看这张图")

    system = fake.messages[0].content
    assert "画幅 320×240" in system
    assert "修订号 1" in system
    assert "底图" in system
    assert "当前无选区" in system


async def test_existing_selection_is_given_to_the_planner(
    signed_in: httpx.AsyncClient, fake_planner
):
    fake = fake_planner(tool_call("replace_region", {"prompt": "改成黑色"}))
    session = await open_session(signed_in)
    selected = await signed_in.post(
        f"/api/sessions/{session['id']}/selection",
        json={"revision": session["revision"], "points": [{"x": 0.5, "y": 0.5}]},
    )
    assert selected.status_code == 200

    turn = await send(signed_in, session["id"], "骨头改成黑色")

    assert "已有选区" in fake.messages[0].content
    assert [step["tool"] for step in turn["steps"]] == ["replace_region"]


async def test_unregistered_tool_is_refused(signed_in: httpx.AsyncClient, fake_planner):
    fake_planner(tool_call("teleport_subject", {}))
    session_id = (await open_session(signed_in))["id"]

    turn = await send(signed_in, session_id, "把主体传送走")

    assert turn["steps"] == []
    assert "执行不了" in turn["reply"]


async def test_illegal_params_are_refused(signed_in: httpx.AsyncClient, fake_planner):
    fake_planner(tool_call("generate_image", {"prompt": "  ", "count": 99}))
    session_id = (await open_session(signed_in))["id"]

    turn = await send(signed_in, session_id, "随便来一张")

    assert turn["steps"] == []
    assert "执行不了" in turn["reply"]


async def test_results_join_the_wall_without_switching_current(
    signed_in: httpx.AsyncClient, fake_planner
):
    fake_planner(tool_call("generate_image", PROMPT))
    session = await open_session(signed_in)
    turn = await send(signed_in, session["id"], "换一张")

    await run_tool({}, uuid.UUID(turn["steps"][0]["run_id"]))

    updated = (await signed_in.get(f"/api/sessions/{session['id']}")).json()
    assert len(updated["assets"]) == 3
    assert updated["current_asset_id"] == session["current_asset_id"]
    assert updated["revision"] == 1

    turns = (await signed_in.get(f"/api/sessions/{session['id']}/messages")).json()
    assert turns[-1]["status"] == "succeeded"
    assert turns[-1]["steps"][0]["status"] == "succeeded"


async def test_conversation_is_returned_in_order(signed_in: httpx.AsyncClient, fake_planner):
    fake_planner(AIMessage(content="好的。"))
    session_id = (await open_session(signed_in))["id"]

    await send(signed_in, session_id, "第一句")
    await send(signed_in, session_id, "第二句")

    turns = (await signed_in.get(f"/api/sessions/{session_id}/messages")).json()
    assert [turn["goal"] for turn in turns] == ["第一句", "第二句"]


@pytest.mark.parametrize("provider", ["deepseek", "dashscope"])
async def test_missing_api_key_fails_the_turn(signed_in: httpx.AsyncClient, monkeypatch, provider):
    """模型不可用时必须明确失败，不能伪造成功结果。"""
    settings = get_settings()
    monkeypatch.setattr(settings, "planner_provider", provider)
    monkeypatch.setattr(settings, f"{provider}_api_key", "")
    planner.cache_clear()
    session_id = (await open_session(signed_in))["id"]

    turn = await send(signed_in, session_id, "换个背景")

    planner.cache_clear()
    assert turn["status"] == "failed"
    assert f"{provider.upper()}_API_KEY" in turn["error"]


async def test_blank_message_is_rejected(signed_in: httpx.AsyncClient):
    session_id = (await open_session(signed_in))["id"]

    response = await signed_in.post(f"/api/sessions/{session_id}/messages", json={"text": "   "})

    assert response.status_code == 422


async def test_messages_require_authentication(client: httpx.AsyncClient):
    path = f"/api/sessions/{uuid.uuid4()}/messages"

    assert (await client.get(path)).status_code == 401
    assert (await client.post(path, json={"text": "你好"})).status_code == 401


def test_cyclic_dependencies_are_rejected():
    from app.agent.plan import PlanError, assemble

    with pytest.raises(PlanError, match="循环"):
        assemble(
            [
                {"id": "a", "tool": "flip_layer", "params": {}, "depends_on": ["b"]},
                {"id": "b", "tool": "flip_layer", "params": {}, "depends_on": ["a"]},
            ]
        )


def test_plan_longer_than_limit_is_rejected():
    from app.agent.plan import MAX_STEPS, PlanError, assemble

    with pytest.raises(PlanError, match="超过"):
        assemble([{"tool": "flip_layer", "params": {}}] * (MAX_STEPS + 1))


async def test_multi_step_plan_waits_for_confirm(signed_in: httpx.AsyncClient, fake_planner):
    fake_planner(
        tool_calls(
            ("flip_layer", {"direction": "horizontal"}),
            ("rotate_layer", {"angle": 15}),
        )
    )
    session_id = (await open_session(signed_in))["id"]

    turn = await send(signed_in, session_id, "水平翻转再转 15 度")

    assert turn["status"] == "queued"
    assert "没太理解" not in turn["reply"]
    assert "确认后开始" in turn["reply"]
    assert [step["tool"] for step in turn["steps"]] == ["flip_layer", "rotate_layer"]
    assert turn["steps"][1]["depends_on"] == ["s1"]
    assert all(step["run_id"] is None for step in turn["steps"])

    session = (await signed_in.get(f"/api/sessions/{session_id}")).json()
    assert session["document"]["layers"][0]["transform"]["scale_x"] == 1


async def test_flip_steps_show_their_direction(signed_in: httpx.AsyncClient, fake_planner):
    fake_planner(
        tool_calls(
            ("flip_layer", {"direction": "horizontal"}),
            ("flip_layer", {"direction": "vertical"}),
        )
    )
    session_id = (await open_session(signed_in))["id"]

    turn = await send(signed_in, session_id, "水平翻转再垂直翻转")

    assert [step["label"] for step in turn["steps"]] == ["水平翻转", "垂直翻转"]
    assert "水平翻转、垂直翻转" in turn["reply"]


async def test_confirm_runs_dependent_steps_in_order(signed_in: httpx.AsyncClient, fake_planner):
    fake_planner(
        tool_calls(
            ("flip_layer", {"direction": "horizontal"}),
            ("rotate_layer", {"angle": 15}),
        )
    )
    session_id = (await open_session(signed_in))["id"]
    turn = await send(signed_in, session_id, "翻转并旋转")

    confirmed = (
        await signed_in.post(f"/api/sessions/{session_id}/messages/{turn['id']}/confirm")
    ).json()
    layer = (
        await signed_in.get(f"/api/sessions/{session_id}")
    ).json()["document"]["layers"][0]

    assert confirmed["status"] == "succeeded"
    assert [step["status"] for step in confirmed["steps"]] == ["succeeded", "succeeded"]
    assert layer["transform"]["scale_x"] == -1
    assert layer["transform"]["rotation"] == 15


async def test_queued_step_unblocks_the_next(signed_in: httpx.AsyncClient, fake_planner):
    fake_planner(
        tool_calls(
            ("remove_background", {}),
            ("flip_layer", {"direction": "horizontal"}),
        )
    )
    session = await open_session(signed_in)
    turn = await send(signed_in, session["id"], "去背景再水平翻转")
    started = (
        await signed_in.post(f"/api/sessions/{session['id']}/messages/{turn['id']}/confirm")
    ).json()

    assert started["status"] == "running"
    assert started["steps"][0]["run_id"]
    assert started["steps"][1]["run_id"] is None

    await run_tool({}, uuid.UUID(started["steps"][0]["run_id"]))
    finished = (await signed_in.get(f"/api/sessions/{session['id']}/messages")).json()[-1]
    updated = (await signed_in.get(f"/api/sessions/{session['id']}")).json()

    assert finished["status"] == "succeeded"
    assert [step["status"] for step in finished["steps"]] == ["succeeded", "succeeded"]
    assert updated["document"]["layers"][0]["transform"]["scale_x"] == -1


async def test_two_layers_in_one_turn_share_the_same_selection(
    signed_in: httpx.AsyncClient, fake_planner
):
    """选区被钉进每一步，第一步清除选区、修订号递增都不影响第二步。"""
    fake_planner(
        tool_calls(
            ("replace_region", {"prompt": "改成红色", "layer_id": "subject"}),
            ("replace_region", {"prompt": "改成蓝色", "layer_id": "background"}),
        )
    )
    session = await open_session(signed_in, image=scene())
    before = await apply(signed_in, session["id"], "split_layers")
    await select(signed_in, session["id"], before["revision"], points=[{"x": 0.5, "y": 0.5}])

    turn = await send(signed_in, session["id"], "主体改红色，背景改蓝色")
    await signed_in.post(f"/api/sessions/{session['id']}/messages/{turn['id']}/confirm")
    finished = await settle(signed_in, session["id"])
    after = (await signed_in.get(f"/api/sessions/{session['id']}")).json()

    assert finished["status"] == "succeeded"
    for layer_id in ("subject", "background"):
        assert layers(after)[layer_id]["asset_id"] != layers(before)[layer_id]["asset_id"]


async def test_selection_expires_when_the_plan_changes_the_canvas(
    signed_in: httpx.AsyncClient, sequence_planner
):
    planner = sequence_planner(
        tool_calls(
            ("crop_canvas", {"ratio": "1:1"}),
            ("replace_region", {"prompt": "改成红色"}),
        ),
        tool_call("replace_region", {"prompt": "改成红色"}),
    )
    session = await open_session(signed_in)
    await select(signed_in, session["id"], session["revision"], points=[{"x": 0.5, "y": 0.5}])

    turn = await send(signed_in, session["id"], "先裁成正方形再把选区改成红色")
    await signed_in.post(f"/api/sessions/{session['id']}/messages/{turn['id']}/confirm")
    finished = await settle(signed_in, session["id"])
    failed = next(step for step in finished["steps"] if step["tool"] == "replace_region")

    assert finished["status"] == "failed"
    assert len(planner.calls) == 1
    assert "选区失效" in await error_of(signed_in, failed["run_id"])


async def test_cancel_drops_unstarted_steps(signed_in: httpx.AsyncClient, fake_planner):
    fake_planner(
        tool_calls(
            ("flip_layer", {"direction": "horizontal"}),
            ("rotate_layer", {"angle": 10}),
        )
    )
    session_id = (await open_session(signed_in))["id"]
    turn = await send(signed_in, session_id, "翻转再旋转")

    canceled = (
        await signed_in.post(f"/api/sessions/{session_id}/messages/{turn['id']}/cancel")
    ).json()
    session = (await signed_in.get(f"/api/sessions/{session_id}")).json()

    assert canceled["status"] == "canceled"
    assert [step["status"] for step in canceled["steps"]] == ["canceled", "canceled"]
    assert session["document"]["layers"][0]["transform"]["scale_x"] == 1


async def test_failed_step_can_be_retried(signed_in: httpx.AsyncClient, sequence_planner):
    sequence_planner(
        tool_call("replace_region", {"prompt": "改成黑色", "layer_id": "不存在的层"}),
        AIMessage(content="无法修正"),
    )
    session_id = (await open_session(signed_in))["id"]
    turn = await send(signed_in, session_id, "把不存在的层换成黑色")

    await run_tool({}, uuid.UUID(turn["steps"][0]["run_id"]))
    failed = (await signed_in.get(f"/api/sessions/{session_id}/messages")).json()[-1]
    assert failed["status"] == "failed"

    retried = (
        await signed_in.post(f"/api/sessions/{session_id}/messages/{failed['id']}/retry")
    ).json()
    assert retried["status"] == "running"
    assert retried["steps"][0]["run_id"] != failed["steps"][0]["run_id"]


async def test_recent_turns_are_included_in_prompt(signed_in: httpx.AsyncClient, fake_planner):
    session_id = (await open_session(signed_in))["id"]

    fake_planner(AIMessage(content="好的"))
    await send(signed_in, session_id, "把背景换成海滩")

    second = fake_planner(AIMessage(content="明白"))
    await send(signed_in, session_id, "再加一只海鸥")

    system = second.messages[0].content
    assert "把背景换成海滩" in system
    assert "好的" in system
    # 当前指令走 HumanMessage，不应重复出现在记忆里
    assert "再加一只海鸥" not in system


async def test_memory_keeps_only_recent_turns(signed_in: httpx.AsyncClient, fake_planner):
    session_id = (await open_session(signed_in))["id"]
    fake_planner(AIMessage(content="好的"))
    for index in range(1, 7):
        await send(signed_in, session_id, f"第{index}条指令")

    last = fake_planner(AIMessage(content="明白"))
    await send(signed_in, session_id, "第7条指令")

    system = last.messages[0].content
    assert "第1条指令" not in system
    assert "第2条指令" in system
    assert "第6条指令" in system


async def test_replan_adds_split_layers_and_completes_after_confirm(
    signed_in: httpx.AsyncClient, sequence_planner
):
    planner = sequence_planner(
        tool_call("replace_region", {"prompt": "改成黑色", "layer_id": "subject"}),
        tool_calls(
            ("split_layers", {}),
            ("replace_region", {"prompt": "改成黑色", "layer_id": "subject"}),
        ),
    )
    before = await open_session(signed_in, image=scene())
    session_id = before["id"]
    turn = await send(signed_in, session_id, "先把商品独立成层，再把商品改黑")

    # 首版计划漏拆层，第一步失败后应补齐拆层并停在待确认状态，确认前画布不变
    await run_tool({}, uuid.UUID(turn["steps"][0]["run_id"]))
    pending = (await signed_in.get(f"/api/sessions/{session_id}/messages")).json()[-1]
    during = (await signed_in.get(f"/api/sessions/{session_id}")).json()

    assert len(planner.calls) == 2
    assert pending["status"] == "queued"
    assert [step["tool"] for step in pending["steps"]] == ["split_layers", "replace_region"]
    assert [step["label"] for step in pending["steps"]] == [
        "拆层",
        "局部替换（subject：改成黑色）",
    ]
    assert "已重新规划" in pending["reply"]
    assert during["revision"] == before["revision"]
    assert during["document"] == before["document"]

    # 确认后依次执行拆层与主体改黑，背景层不被 replace_region 改动
    confirmed = await signed_in.post(
        f"/api/sessions/{session_id}/messages/{pending['id']}/confirm"
    )
    assert confirmed.status_code == 200
    after_split_turn = (await signed_in.get(f"/api/sessions/{session_id}/messages")).json()[-1]
    await run_tool({}, uuid.UUID(after_split_turn["steps"][0]["run_id"]))
    after_split = (await signed_in.get(f"/api/sessions/{session_id}")).json()

    finished = await settle(signed_in, session_id)
    after = (await signed_in.get(f"/api/sessions/{session_id}")).json()

    assert finished["status"] == "succeeded"
    assert [step["status"] for step in finished["steps"]] == ["succeeded", "succeeded"]
    assert layers(after)["subject"]["asset_id"] != layers(after_split)["subject"]["asset_id"]
    assert layers(after)["background"] == layers(after_split)["background"]


@pytest.mark.parametrize(
    ("goal", "first_layer", "revised_msg", "reason"),
    [
        (
            "把不存在的层换成黑色",
            "不存在的层",
            tool_call("flip_layer", {"direction": "horizontal"}),
            "偏离",
        ),
        (
            "把标题层改黑",
            "标题层",
            tool_call("replace_region", {"prompt": "改成黑色", "layer_id": "base"}),
            "具体的图层名",
        ),
    ],
)
async def test_replan_rejects_intent_drift_and_ungrounded_layer_swap(
    signed_in: httpx.AsyncClient,
    sequence_planner,
    goal: str,
    first_layer: str,
    revised_msg: AIMessage,
    reason: str,
):
    planner = sequence_planner(
        tool_call("replace_region", {"prompt": "改成黑色", "layer_id": first_layer}),
        revised_msg,
    )
    before = await open_session(signed_in, image=scene())
    session_id = before["id"]
    await send(signed_in, session_id, goal)

    finished = await settle(signed_in, session_id)
    after = (await signed_in.get(f"/api/sessions/{session_id}")).json()

    assert len(planner.calls) == 2
    assert finished["status"] == "failed"
    assert reason in (finished["error"] or "")
    assert [step["tool"] for step in finished["steps"]] == ["replace_region"]
    assert after["revision"] == before["revision"]
    assert after["document"] == before["document"]


async def test_provider_error_never_triggers_replan(
    signed_in: httpx.AsyncClient, sequence_planner, monkeypatch
):
    async def unavailable(*args, **kwargs):
        raise ProviderError("图像服务暂时不可用")

    monkeypatch.setattr(get_image_provider(), "edit", unavailable)
    planner = sequence_planner(
        tool_call("replace_region", {"prompt": "改成黑色", "layer_id": "base"}),
        tool_call("flip_layer", {"direction": "horizontal"}),
    )
    before = await open_session(signed_in, image=scene())
    session_id = before["id"]
    await send(signed_in, session_id, "把底图改成黑色")

    finished = await settle(signed_in, session_id)
    after = (await signed_in.get(f"/api/sessions/{session_id}")).json()

    assert len(planner.calls) == 1
    assert finished["status"] == "failed"
    assert "图像服务暂时不可用" in (finished["error"] or "")
    assert after["revision"] == before["revision"]
    assert after["document"] == before["document"]


async def test_sync_canvas_tool_missing_layer_triggers_replan_end_to_end(
    signed_in: httpx.AsyncClient, sequence_planner
):
    planner = sequence_planner(
        tool_call("flip_layer", {"direction": "horizontal", "layer_id": "主体层"}),
        tool_call("flip_layer", {"direction": "horizontal", "layer_id": "subject"}),
    )
    session_id = (await open_session(signed_in, image=scene()))["id"]
    await apply(signed_in, session_id, "split_layers")

    turn = await send(signed_in, session_id, "把主体层水平翻转")
    after = (await signed_in.get(f"/api/sessions/{session_id}")).json()

    assert len(planner.calls) == 2
    assert turn["status"] == "succeeded"
    assert [step["tool"] for step in turn["steps"]] == ["flip_layer"]
    assert layers(after)["subject"]["transform"]["scale_x"] == -1
    assert layers(after)["background"]["transform"]["scale_x"] == 1


async def test_replan_is_attempted_only_once(signed_in: httpx.AsyncClient, sequence_planner):
    planner = sequence_planner(
        tool_call("replace_region", {"prompt": "改成黑色", "layer_id": "subject"}),
        tool_calls(
            ("split_layers", {}),
            ("replace_region", {"prompt": "改成黑色", "layer_id": "还是不存在的层"}),
        ),
    )
    session_id = (await open_session(signed_in, image=scene()))["id"]
    turn = await send(signed_in, session_id, "先把主体拆出来再改黑")
    await run_tool({}, uuid.UUID(turn["steps"][0]["run_id"]))

    pending = (await signed_in.get(f"/api/sessions/{session_id}/messages")).json()[-1]
    assert pending["status"] == "queued"
    await signed_in.post(f"/api/sessions/{session_id}/messages/{pending['id']}/confirm")
    finished = await settle(signed_in, session_id)

    assert finished["status"] == "failed"
    assert len(planner.calls) == 2


async def _load_image(asset_id: str) -> Image.Image:
    async with SessionFactory() as db:
        asset = await db.get(Asset, uuid.UUID(asset_id))
        assert asset is not None
        raw = await storage.get(asset.storage_key)
    return Image.open(BytesIO(raw)).convert("RGBA")


async def test_replan_replaces_first_failed_and_second_pending_step(
    signed_in: httpx.AsyncClient, sequence_planner
):
    sequence_planner(
        tool_calls(
            ("replace_region", {"prompt": "改成黑色", "layer_id": "底图层"}),
            ("rotate_layer", {"angle": 10}),
        ),
        tool_call("replace_region", {"prompt": "改成黑色", "layer_id": "base"}),
    )
    session_id = (await open_session(signed_in))["id"]
    turn = await send(signed_in, session_id, "把底图层改黑再旋转")
    await signed_in.post(f"/api/sessions/{session_id}/messages/{turn['id']}/confirm")

    finished = await settle(signed_in, session_id)
    assert finished["status"] == "succeeded"
    assert [step["tool"] for step in finished["steps"]] == ["replace_region"]
    assert [step["status"] for step in finished["steps"]] == ["succeeded"]


async def test_replan_supersedes_replaced_pending_steps_and_preserves_succeeded(
    signed_in: httpx.AsyncClient, sequence_planner
):
    sequence_planner(
        tool_calls(
            ("flip_layer", {"direction": "horizontal"}),
            ("replace_region", {"prompt": "改成黑色", "layer_id": "底图层"}),
            ("rotate_layer", {"angle": 10}),
        ),
        tool_call("replace_region", {"prompt": "改成黑色", "layer_id": "base"}),
    )
    session_id = (await open_session(signed_in))["id"]
    turn = await send(signed_in, session_id, "先翻转，再把底图层改黑，最后旋转")
    await signed_in.post(f"/api/sessions/{session_id}/messages/{turn['id']}/confirm")

    finished = await settle(signed_in, session_id)
    assert finished["status"] == "succeeded"
    assert [step["tool"] for step in finished["steps"]] == ["flip_layer", "replace_region"]
    assert [step["status"] for step in finished["steps"]] == ["succeeded", "succeeded"]


async def test_replan_preserves_pinned_mask_after_selection_cleared(
    signed_in: httpx.AsyncClient, sequence_planner, monkeypatch
):
    async def solid_red(request, on_progress=None):
        source = Image.open(BytesIO(request.image)).convert("RGBA")
        out = BytesIO()
        Image.new("RGBA", source.size, (220, 40, 40, 255)).save(out, format="PNG")
        return [out.getvalue()]

    monkeypatch.setattr(get_image_provider(), "edit", solid_red)
    sequence_planner(
        tool_call("replace_region", {"prompt": "改成红色", "layer_id": "底图层"}),
        tool_call("replace_region", {"prompt": "改成红色", "layer_id": "base"}),
    )
    before = await open_session(signed_in, image=scene())
    session_id = before["id"]
    selected = await select(
        signed_in,
        session_id,
        before["revision"],
        strokes=[[{"x": 0.48, "y": 0.48}, {"x": 0.52, "y": 0.52}]],
        radius=0.05,
    )
    await send(signed_in, session_id, "把选中区域改成红色")

    # 模拟重规划前当前选区已被清除，修正步骤仍必须沿用原遮罩
    cleared = await signed_in.delete(f"/api/sessions/{session_id}/selection")
    assert cleared.status_code == 204

    finished = await settle(signed_in, session_id)
    after = (await signed_in.get(f"/api/sessions/{session_id}")).json()
    assert finished["status"] == "succeeded"
    assert [step["tool"] for step in finished["steps"]] == ["replace_region"]

    before_img = await _load_image(layers(before)["base"]["asset_id"])
    after_img = await _load_image(layers(after)["base"]["asset_id"])
    async with SessionFactory() as db:
        mask_asset = await db.get(Asset, uuid.UUID(selected["mask"]["id"]))
        assert mask_asset is not None
        mask_luma = to_luma(await storage.get(mask_asset.storage_key), before_img.size)

    before_px = list(before_img.get_flattened_data())
    after_px = list(after_img.get_flattened_data())
    mask_px = list(mask_luma.filter(ImageFilter.GaussianBlur(1.2)).get_flattened_data())
    outside_changed = sum(
        1 for m, b, a in zip(mask_px, before_px, after_px, strict=True) if m == 0 and b != a
    )
    inside_changed = sum(
        1 for m, b, a in zip(mask_px, before_px, after_px, strict=True) if m > 0 and b != a
    )
    assert outside_changed == 0
    assert inside_changed > 0
    assert after_img.getpixel((0, 0)) == before_img.getpixel((0, 0))


async def test_replan_stops_when_pinned_mask_expires_after_resize(
    signed_in: httpx.AsyncClient, sequence_planner
):
    planner = sequence_planner(
        tool_calls(
            ("crop_canvas", {"ratio": "1:1"}),
            ("replace_region", {"prompt": "改成红色"}),
        ),
        tool_call("replace_region", {"prompt": "改成红色"}),
    )
    session = await open_session(signed_in, image=scene())
    session_id = session["id"]
    await select(
        signed_in,
        session_id,
        session["revision"],
        strokes=[[{"x": 0.48, "y": 0.48}, {"x": 0.52, "y": 0.52}]],
        radius=0.05,
    )
    turn = await send(signed_in, session_id, "先裁成正方形再把选区改成红色")
    await signed_in.post(f"/api/sessions/{session_id}/messages/{turn['id']}/confirm")

    finished = await settle(signed_in, session_id)
    after = (await signed_in.get(f"/api/sessions/{session_id}")).json()
    failed = next(step for step in finished["steps"] if step["tool"] == "replace_region")

    assert len(planner.calls) == 1
    assert finished["status"] == "failed"
    assert "选区失效" in await error_of(signed_in, failed["run_id"])
    # 只生效了裁剪，没有把整层拿去做 replace_region
    assert after["revision"] == session["revision"] + 1


async def test_replan_stops_when_pinned_mask_asset_is_missing(
    signed_in: httpx.AsyncClient, sequence_planner
):
    planner = sequence_planner(
        tool_call("replace_region", {"prompt": "改成红色", "layer_id": "底图层"}),
        tool_call("replace_region", {"prompt": "改成红色", "layer_id": "base"}),
    )
    before = await open_session(signed_in, image=scene())
    session_id = before["id"]
    selected = await select(
        signed_in,
        session_id,
        before["revision"],
        strokes=[[{"x": 0.48, "y": 0.48}, {"x": 0.52, "y": 0.52}]],
        radius=0.05,
    )
    turn = await send(signed_in, session_id, "把选中区域改成红色")

    # 第一步因缺层失败并触发重规划，修正步骤继承了原遮罩
    await run_tool({}, uuid.UUID(turn["steps"][0]["run_id"]))
    # 在修正步骤真正执行前删除遮罩素材：绝不能静默退化成整层编辑
    async with SessionFactory() as db:
        await db.execute(delete(Asset).where(Asset.id == uuid.UUID(selected["mask"]["id"])))
        await db.commit()

    finished = await settle(signed_in, session_id)
    after = (await signed_in.get(f"/api/sessions/{session_id}")).json()
    failed = finished["steps"][0]

    assert len(planner.calls) == 2
    assert finished["status"] == "failed"
    assert "选区失效" in await error_of(signed_in, failed["run_id"])
    assert after["revision"] == before["revision"]
    assert after["document"] == before["document"]
