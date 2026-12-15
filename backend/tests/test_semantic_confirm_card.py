"""第 1.3 轮回归测试：受控语义重规划确认卡通道（四类语义失败 + 全部安全不变量）。"""

import asyncio
import uuid

import pytest
from sqlalchemy import select

from app.db import SessionFactory
from app.edits.ocr import TextBox
from app.models import AgentRun, ToolRun
from app.providers import ProviderError, get_image_provider
from app.services import agent, tools
from app.tasks.tools import run_tool
from app.tools import layers as layers_tool
from app.tools.context import FailureKind
from tests import test_agent
from tests.canvas import apply, invoke, layers, scene, settle
from tests.canvas import select as select_canvas
from tests.test_agent import _load_image, send, tool_call, tool_calls
from tests.test_sessions import open_session

signed_in = test_agent.signed_in
sequence_planner = test_agent.sequence_planner


class _SimulatedCrash(BaseException):
    pass


async def _run_ids(session_id: str) -> set[uuid.UUID]:
    async with SessionFactory() as db:
        query = select(ToolRun.id).where(ToolRun.session_id == uuid.UUID(session_id))
        return set(await db.scalars(query))


async def _mean_opaque_brightness(asset_id: str) -> float:
    image = (await _load_image(asset_id)).convert("RGBA")
    total = 0.0
    count = 0
    for r, g, b, a in image.get_flattened_data():
        if a > 128:
            total += (r + g + b) / 3.0
            count += 1
    assert count > 0
    return total / count


async def test_missing_prereq_include_text_via_semantic_confirm_card(
    signed_in, sequence_planner, monkeypatch
):
    """缺前置（c01）：split_layers(include_text=True) 经语义确认卡放行，确认前零副作用。"""
    monkeypatch.setattr(
        layers_tool,
        "detect_text",
        lambda _source: [TextBox(text="原价99", x=40, y=20, width=120, height=32)],
    )
    set_text_params = {
        "layer_id": "text-1",
        "text": "限时特惠",
        "font_size": 36,
        "fill": "#ff0000",
    }
    planner = sequence_planner(
        tool_calls(
            ("set_layer_text", set_text_params),
            ("set_layer_opacity", {"layer_id": "text-1", "opacity": 0.8}),
            ("rotate_layer", {"layer_id": "subject", "angle": 15}),
        ),
        tool_calls(
            ("split_layers", {"include_text": True}),
            ("set_layer_text", set_text_params),
            ("set_layer_opacity", {"layer_id": "text-1", "opacity": 0.8}),
            ("rotate_layer", {"layer_id": "subject", "angle": 15}),
        ),
    )
    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    await apply(signed_in, sid, "split_layers", {"include_text": True})
    turn = await send(
        signed_in,
        sid,
        "把画面里的标题文字改成“限时特惠”（字号36、颜色#ff0000）并将文字透明度调到80%，再把主体顺时针旋转15度",
    )
    before = (await signed_in.post(f"{url}/undo")).json()
    assert list(layers(before)) == ["base"]

    msg_url = f"{url}/messages/{turn['id']}"
    assert (await signed_in.post(f"{msg_url}/confirm")).status_code == 200
    pending = await settle(signed_in, sid)

    # 未确认零副作用：状态为 queued，携带显式差异摘要，画布未变
    assert len(planner.calls) == 2
    assert pending["status"] == "queued"
    card = pending["revision_card"]
    assert card is not None and card["mode"] == "semantic_confirm"
    assert [p["tool"] for p in card["added_prereqs"]] == ["split_layers"]
    assert card["added_prereqs"][0]["params"].get("include_text") is True
    during = (await signed_in.get(url)).json()
    assert during["revision"] == before["revision"]
    assert during["document"] == before["document"]

    # 用户确认后真实执行并满足全部约束
    assert (await signed_in.post(f"{msg_url}/confirm")).status_code == 200
    finished = await settle(signed_in, sid)
    after = (await signed_in.get(url)).json()
    assert finished["status"] == "succeeded"
    assert all(s["status"] == "succeeded" for s in finished["steps"])
    by_id = layers(after)
    assert by_id["text-1"]["text"] == "限时特惠"
    assert by_id["text-1"]["font_size"] == 36.0
    assert by_id["text-1"]["fill"] == "#ff0000"
    assert by_id["text-1"]["opacity"] == pytest.approx(0.8)
    assert by_id["subject"]["transform"]["rotation"] == 15.0
    assert by_id["background"]["transform"]["rotation"] == 0.0


async def test_missing_prereq_promote_object_via_semantic_confirm_card(
    signed_in, sequence_planner
):
    """缺前置（c02）：promote_object_to_layer 经语义确认卡放行并自动绑定当前选区遮罩。"""
    planner = sequence_planner(
        tool_calls(
            ("rotate_layer", {"layer_id": "徽标", "angle": 20}),
            ("set_layer_opacity", {"layer_id": "徽标", "opacity": 0.7}),
            ("flip_layer", {"layer_id": "background", "direction": "horizontal"}),
        ),
        tool_calls(
            ("promote_object_to_layer", {"name": "徽标"}),
            ("rotate_layer", {"layer_id": "徽标", "angle": 20}),
            ("set_layer_opacity", {"layer_id": "徽标", "opacity": 0.7}),
            ("flip_layer", {"layer_id": "background", "direction": "horizontal"}),
        ),
    )
    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    session = (await signed_in.get(url)).json()
    await select_canvas(signed_in, sid, session["revision"], points=[{"x": 0.5, "y": 0.5}])
    await apply(signed_in, sid, "promote_object_to_layer", {"name": "徽标"})

    turn = await send(
        signed_in,
        sid,
        "把选中的蓝色徽标独立成名为“徽标”的图层，顺时针旋转20度、透明度调到70%，再把背景水平翻转",
    )
    before = (await signed_in.post(f"{url}/undo")).json()
    await select_canvas(signed_in, sid, before["revision"], points=[{"x": 0.5, "y": 0.5}])

    msg_url = f"{url}/messages/{turn['id']}"
    assert (await signed_in.post(f"{msg_url}/confirm")).status_code == 200
    pending = await settle(signed_in, sid)
    assert len(planner.calls) == 2
    assert pending["status"] == "queued"
    card = pending["revision_card"]
    assert card["mode"] == "semantic_confirm"
    assert [p["tool"] for p in card["added_prereqs"]] == ["promote_object_to_layer"]
    assert (await signed_in.get(url)).json()["document"] == before["document"]

    assert (await signed_in.post(f"{msg_url}/confirm")).status_code == 200
    finished = await settle(signed_in, sid)
    after = (await signed_in.get(url)).json()
    assert finished["status"] == "succeeded"
    by_name = {layer["name"]: layer for layer in after["document"]["layers"]}
    assert by_name["徽标"]["transform"]["rotation"] == 20.0
    assert by_name["徽标"]["opacity"] == pytest.approx(0.7)
    assert layers(after)["background"]["transform"]["scale_x"] == -1.0


async def test_ambiguous_intent_target_remap_and_disambiguation(
    signed_in, sequence_planner, monkeypatch
):
    """意图不清（c03/c04）：角色改名重映射与双文字层语义消歧均通过确认卡展示并执行成功。"""
    # 1) c03: subject -> 商品主体
    planner = sequence_planner(
        tool_calls(
            ("flip_layer", {"layer_id": "subject", "direction": "horizontal"}),
            ("rotate_layer", {"layer_id": "subject", "angle": 25}),
            ("set_layer_opacity", {"layer_id": "subject", "opacity": 0.75}),
        ),
        tool_calls(
            ("flip_layer", {"layer_id": "商品主体", "direction": "horizontal"}),
            ("rotate_layer", {"layer_id": "商品主体", "angle": 25}),
            ("set_layer_opacity", {"layer_id": "商品主体", "opacity": 0.75}),
        ),
    )
    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    await apply(signed_in, sid, "split_layers")
    turn = await send(signed_in, sid, "把商品主体水平翻转，再顺时针旋转25度，最后把透明度调到75%")
    undone = (await signed_in.post(f"{url}/undo")).json()
    await select_canvas(signed_in, sid, undone["revision"], points=[{"x": 0.5, "y": 0.5}])
    before = await apply(signed_in, sid, "promote_object_to_layer", {"name": "商品主体"})

    msg_url = f"{url}/messages/{turn['id']}"
    assert (await signed_in.post(f"{msg_url}/confirm")).status_code == 200
    pending = await settle(signed_in, sid)
    assert len(planner.calls) == 2
    assert pending["status"] == "queued"
    card = pending["revision_card"]
    assert card["mode"] == "semantic_confirm"
    assert len(card["target_remaps"]) == 3
    assert all(
        r["from_layer"] == "subject" and "商品主体" in r["to_layer"]
        for r in card["target_remaps"]
    )
    assert (await signed_in.get(url)).json()["document"] == before["document"]

    assert (await signed_in.post(f"{msg_url}/confirm")).status_code == 200
    finished = await settle(signed_in, sid)
    after = (await signed_in.get(url)).json()
    assert finished["status"] == "succeeded"
    by_name = {layer["name"]: layer for layer in after["document"]["layers"]}
    assert by_name["商品主体"]["transform"]["scale_x"] == -1.0
    assert by_name["商品主体"]["transform"]["rotation"] == 25.0
    assert by_name["商品主体"]["opacity"] == pytest.approx(0.75)

    # 2) c04: 双文字层语义消歧 折扣文字 -> text-1，不误改 text-2
    monkeypatch.setattr(
        layers_tool,
        "detect_text",
        lambda _source: [
            TextBox(text="全场五折", x=30, y=20, width=110, height=30),
            TextBox(text="限时三天", x=180, y=20, width=110, height=30),
        ],
    )
    sequence_planner(
        tool_calls(
            ("split_layers", {"include_text": True}),
            ("set_layer_text", {"layer_id": "折扣文字", "text": "全场三折", "font_size": 40}),
            ("move_layer", {"layer_id": "subject", "dx": 20}),
        ),
        tool_calls(
            ("set_layer_text", {"layer_id": "text-1", "text": "全场三折", "font_size": 40}),
            ("move_layer", {"layer_id": "subject", "dx": 20}),
        ),
    )
    sid2 = (await open_session(signed_in, image=scene()))["id"]
    url2 = f"/api/sessions/{sid2}"
    turn2 = await send(
        signed_in,
        sid2,
        "先拆出文字层，把促销折扣文字改成“全场三折”（字号40），不要改活动时间文字，再把主体向右移动20像素",
    )
    msg_url2 = f"{url2}/messages/{turn2['id']}"
    assert (await signed_in.post(f"{msg_url2}/confirm")).status_code == 200
    pending2 = await settle(signed_in, sid2)
    assert pending2["status"] == "queued"
    assert pending2["revision_card"]["target_remaps"][0]["from_layer"] == "折扣文字"
    assert "text-1" in pending2["revision_card"]["target_remaps"][0]["to_layer"]

    assert (await signed_in.post(f"{msg_url2}/confirm")).status_code == 200
    finished2 = await settle(signed_in, sid2)
    after2 = (await signed_in.get(url2)).json()
    assert finished2["status"] == "succeeded"
    assert layers(after2)["text-1"]["text"] == "全场三折"
    assert layers(after2)["text-1"]["font_size"] == 40.0
    assert layers(after2)["text-2"]["text"] == "限时三天"
    assert layers(after2)["subject"]["transform"]["x"] == 20.0


async def test_needs_reorder_restore_visibility_and_non_commutative_crop_move(
    signed_in, sequence_planner
):
    """需重排（c05/c06）：插入恢复显隐与非交换几何重排（先裁剪后移动）通过确认卡执行成功。"""
    # 1) c05: 双层已隐藏，插入 set_layer_visible(subject, True)
    sequence_planner(
        tool_calls(
            ("set_layer_visible", {"layer_id": "background", "visible": False}),
            ("set_layer_visible", {"layer_id": "subject", "visible": False}),
            ("rotate_layer", {"angle": 15}),
            ("set_layer_opacity", {"layer_id": "subject", "opacity": 0.8}),
        ),
        tool_calls(
            ("set_layer_visible", {"layer_id": "subject", "visible": True}),
            ("rotate_layer", {"layer_id": "subject", "angle": 15}),
            ("set_layer_opacity", {"layer_id": "subject", "opacity": 0.8}),
        ),
    )
    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    await apply(signed_in, sid, "split_layers")
    turn = await send(
        signed_in, sid, "把背景隐藏，保留主体显示并把主体顺时针旋转15度、透明度调到80%"
    )
    msg_url = f"{url}/messages/{turn['id']}"
    assert (await signed_in.post(f"{msg_url}/confirm")).status_code == 200
    pending = await settle(signed_in, sid)
    assert pending["status"] == "queued"
    assert [p["tool"] for p in pending["revision_card"]["added_prereqs"]] == ["set_layer_visible"]

    assert (await signed_in.post(f"{msg_url}/confirm")).status_code == 200
    finished = await settle(signed_in, sid)
    after = (await signed_in.get(url)).json()
    assert finished["status"] == "succeeded"
    assert layers(after)["background"]["visible"] is False
    assert layers(after)["subject"]["visible"] is True
    assert layers(after)["subject"]["transform"]["rotation"] == 15.0
    assert layers(after)["subject"]["opacity"] == pytest.approx(0.8)

    # 2) c06: 非交换几何重排（crop_canvas 移到 move_layer 之前）
    sequence_planner(
        tool_calls(
            ("move_layer", {"layer_id": "subject", "x": 10, "y": 20}),
            ("crop_canvas", {"ratio": "1:1"}),
            ("rotate_layer", {"layer_id": "subject", "angle": 15}),
        ),
        tool_calls(
            ("split_layers", {}),
            ("crop_canvas", {"ratio": "1:1"}),
            ("move_layer", {"layer_id": "subject", "x": 10, "y": 20}),
            ("rotate_layer", {"layer_id": "subject", "angle": 15}),
        ),
    )
    sid2 = (await open_session(signed_in, image=scene()))["id"]
    url2 = f"/api/sessions/{sid2}"
    await apply(signed_in, sid2, "split_layers")
    turn2 = await send(
        signed_in,
        sid2,
        "先把画布裁成1:1，再把主体移动到裁后画布的坐标(10, 20)，最后把主体顺时针旋转15度",
    )
    before2 = (await signed_in.post(f"{url2}/undo")).json()
    msg_url2 = f"{url2}/messages/{turn2['id']}"
    assert (await signed_in.post(f"{msg_url2}/confirm")).status_code == 200
    pending2 = await settle(signed_in, sid2)
    assert pending2["status"] == "queued"
    card2 = pending2["revision_card"]
    assert card2["mode"] == "semantic_confirm"
    assert len(card2["order_changes"]) == 1
    assert card2["order_changes"][0]["moved_tool"] == "crop_canvas"
    assert card2["order_changes"][0]["relative_to_tool"] == "move_layer"
    assert "crop_canvas" in pending2["reply"] and "move_layer" in pending2["reply"]
    assert (await signed_in.get(url2)).json()["document"] == before2["document"]

    assert (await signed_in.post(f"{msg_url2}/confirm")).status_code == 200
    finished2 = await settle(signed_in, sid2)
    after2 = (await signed_in.get(url2)).json()
    assert finished2["status"] == "succeeded"
    assert (after2["document"]["width"], after2["document"]["height"]) == (240, 240)
    assert layers(after2)["subject"]["transform"]["x"] == 10.0
    assert layers(after2)["subject"]["transform"]["y"] == 20.0
    assert layers(after2)["subject"]["transform"]["rotation"] == 15.0
    assert layers(after2)["background"]["transform"]["x"] == -40.0


async def test_c06_diff_summary_exposes_order_issue_and_cancel_leaves_canvas_unchanged(
    signed_in, sequence_planner
):
    """安全不变量（c06）：顺序变更与顺序风险均在确认卡中一眼可见，用户拒绝/取消后画布完全不变。"""
    # 情形 A：语义重排确认卡展示 order_changes，取消后零写入
    sequence_planner(
        tool_calls(
            ("move_layer", {"layer_id": "subject", "x": 10, "y": 20}),
            ("crop_canvas", {"ratio": "1:1"}),
            ("rotate_layer", {"layer_id": "subject", "angle": 15}),
        ),
        tool_calls(
            ("split_layers", {}),
            ("crop_canvas", {"ratio": "1:1"}),
            ("move_layer", {"layer_id": "subject", "x": 10, "y": 20}),
            ("rotate_layer", {"layer_id": "subject", "angle": 15}),
        ),
    )
    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    await apply(signed_in, sid, "split_layers")
    turn = await send(
        signed_in,
        sid,
        "先把画布裁成1:1，再把主体移动到裁后画布的坐标(10, 20)，最后把主体顺时针旋转15度",
    )
    before = (await signed_in.post(f"{url}/undo")).json()
    msg_url = f"{url}/messages/{turn['id']}"
    assert (await signed_in.post(f"{msg_url}/confirm")).status_code == 200
    pending = await settle(signed_in, sid)
    assert pending["status"] == "queued"
    assert pending["revision_card"]["order_changes"][0]["orig_order"] == [
        "move_layer",
        "crop_canvas",
    ]
    assert pending["revision_card"]["order_changes"][0]["new_order"] == [
        "crop_canvas",
        "move_layer",
    ]
    runs_before_cancel = await _run_ids(sid)

    canceled = (await signed_in.post(f"{msg_url}/cancel")).json()
    assert canceled["status"] == "canceled"
    assert await _run_ids(sid) == runs_before_cancel
    after = (await signed_in.get(url)).json()
    assert after["revision"] == before["revision"]
    assert after["document"] == before["document"]
    assert (await signed_in.post(f"{msg_url}/confirm")).status_code == 409
    assert (await signed_in.post(f"{msg_url}/retry")).status_code == 409

    # 情形 B：若提议保持先移动后裁剪错序，确认卡 warnings 直接暴露非交换顺序风险，取消后画布不变
    sequence_planner(
        tool_calls(
            ("move_layer", {"layer_id": "subject", "x": 10, "y": 20}),
            ("crop_canvas", {"ratio": "1:1"}),
            ("rotate_layer", {"layer_id": "subject", "angle": 15}),
        ),
        tool_calls(
            ("split_layers", {}),
            ("move_layer", {"layer_id": "subject", "x": 10, "y": 20}),
            ("crop_canvas", {"ratio": "1:1"}),
            ("rotate_layer", {"layer_id": "subject", "angle": 15}),
        ),
    )
    sid2 = (await open_session(signed_in, image=scene()))["id"]
    url2 = f"/api/sessions/{sid2}"
    await apply(signed_in, sid2, "split_layers")
    turn2 = await send(
        signed_in,
        sid2,
        "先把画布裁成1:1，再把主体移动到裁后画布的坐标(10, 20)，最后把主体顺时针旋转15度",
    )
    before2 = (await signed_in.post(f"{url2}/undo")).json()
    msg_url2 = f"{url2}/messages/{turn2['id']}"
    assert (await signed_in.post(f"{msg_url2}/confirm")).status_code == 200
    pending2 = await settle(signed_in, sid2)
    assert pending2["status"] == "queued"
    assert any(
        "顺序风险" in w and "crop_canvas" in w for w in pending2["revision_card"]["warnings"]
    )
    runs_before_cancel2 = await _run_ids(sid2)

    assert (await signed_in.post(f"{msg_url2}/cancel")).json()["status"] == "canceled"
    assert await _run_ids(sid2) == runs_before_cancel2
    assert (await signed_in.get(url2)).json()["document"] == before2["document"]


async def test_needs_param_change_crop_and_infra_local_fallback(
    signed_in, sequence_planner, monkeypatch
):
    """需改参（c07/c08）：NON_RECOVERABLE 合法改参与 INFRA 本地 adjust_image 替代。"""
    # 1) c07: crop_canvas 过小裁剪框 -> ratio="1:1"
    sequence_planner(
        tool_calls(
            ("crop_canvas", {"rect": {"x": 0.48, "y": 0.45, "width": 0.05, "height": 0.05}}),
            ("rotate_layer", {"layer_id": "subject", "angle": 18}),
            ("set_layer_opacity", {"layer_id": "subject", "opacity": 0.85}),
        ),
        tool_calls(
            ("crop_canvas", {"ratio": "1:1"}),
            ("rotate_layer", {"layer_id": "subject", "angle": 18}),
            ("set_layer_opacity", {"layer_id": "subject", "opacity": 0.85}),
        ),
    )
    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    before = await apply(signed_in, sid, "split_layers")
    turn = await send(
        signed_in,
        sid,
        "把画布居中裁成1:1正方形（最短边不小于64像素），再把主体顺时针旋转18度、透明度调到85%",
    )
    msg_url = f"{url}/messages/{turn['id']}"
    assert (await signed_in.post(f"{msg_url}/confirm")).status_code == 200
    pending = await settle(signed_in, sid)
    assert pending["status"] == "queued"
    card = pending["revision_card"]
    assert card["mode"] == "semantic_confirm"
    assert card["failure_kind"] == "non_recoverable"
    changed_fields = {c["field"] for item in card["param_changes"] for c in item["changes"]}
    assert {"rect", "ratio"} <= changed_fields
    assert (await signed_in.get(url)).json()["document"] == before["document"]

    assert (await signed_in.post(f"{msg_url}/confirm")).status_code == 200
    finished = await settle(signed_in, sid)
    after = (await signed_in.get(url)).json()
    assert finished["status"] == "succeeded"
    assert after["document"]["width"] == after["document"]["height"] >= 64
    assert layers(after)["subject"]["transform"]["rotation"] == 18.0
    assert layers(after)["subject"]["opacity"] == pytest.approx(0.85)

    # 2) c08: replace_region 撞 ProviderError(INFRA) -> adjust_image 本地降级
    sid2 = (await open_session(signed_in, image=scene()))["id"]
    url2 = f"/api/sessions/{sid2}"
    before2 = await apply(signed_in, sid2, "split_layers")
    brightness_before = await _mean_opaque_brightness(layers(before2)["subject"]["asset_id"])

    async def broken_provider(*args, **kwargs):
        raise ProviderError("上游生图服务超时不可用")

    monkeypatch.setattr(get_image_provider(), "edit", broken_provider)
    sequence_planner(
        tool_calls(
            ("replace_region", {"layer_id": "subject", "prompt": "把主体明显调亮"}),
            ("flip_layer", {"layer_id": "subject", "direction": "horizontal"}),
            ("rotate_layer", {"layer_id": "subject", "angle": 15}),
        ),
        tool_calls(
            ("adjust_image", {"layer_id": "subject", "brightness": 0.35}),
            ("flip_layer", {"layer_id": "subject", "direction": "horizontal"}),
            ("rotate_layer", {"layer_id": "subject", "angle": 15}),
        ),
    )
    turn2 = await send(signed_in, sid2, "把主体画面明显调亮一些，再把主体水平翻转、顺时针旋转15度")
    msg_url2 = f"{url2}/messages/{turn2['id']}"
    assert (await signed_in.post(f"{msg_url2}/confirm")).status_code == 200
    pending2 = await settle(signed_in, sid2)
    assert pending2["status"] == "queued"
    card2 = pending2["revision_card"]
    assert card2["mode"] == "semantic_confirm"
    assert card2["failure_kind"] == "infra"
    assert card2["tool_replacements"][0]["from_tool"] == "replace_region"
    assert card2["tool_replacements"][0]["to_tool"] == "adjust_image"
    assert (await signed_in.get(url2)).json()["document"] == before2["document"]

    assert (await signed_in.post(f"{msg_url2}/confirm")).status_code == 200
    finished2 = await settle(signed_in, sid2)
    after2 = (await signed_in.get(url2)).json()
    assert finished2["status"] == "succeeded"
    brightness_after = await _mean_opaque_brightness(layers(after2)["subject"]["asset_id"])
    assert brightness_after - brightness_before >= 10.0
    assert layers(after2)["subject"]["transform"]["scale_x"] == -1.0
    assert layers(after2)["subject"]["transform"]["rotation"] == 15.0


async def test_single_step_semantic_revision_still_requires_confirmation_fail_closed(
    signed_in, sequence_planner
):
    """fail-closed 默认：即便是单步语义修订，也必须以 queued 挂起等待二次确认，绝不自动执行。"""
    sequence_planner(
        tool_call("crop_canvas", {"rect": {"x": 0.48, "y": 0.45, "width": 0.05, "height": 0.05}}),
        tool_call("crop_canvas", {"ratio": "1:1"}),
    )
    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    before = (await signed_in.get(url)).json()

    pending = await send(signed_in, sid, "把画布居中裁成1:1正方形")
    assert pending["status"] == "queued"
    assert len(pending["steps"]) == 1
    assert pending["revision_card"]["mode"] == "semantic_confirm"
    assert (await signed_in.get(url)).json()["document"] == before["document"]
    assert (await signed_in.get(url)).json()["revision"] == before["revision"]


async def test_schema_guard_rejects_hidden_param_tamper_step_budget_and_infra_cloud_retry(
    signed_in, sequence_planner, monkeypatch
):
    """安全不变量：拒绝篡改服务端隐藏参数、超 8 步、INFRA 仍选云端工具以及带遮罩 INFRA 降级。"""
    # 1) 篡改服务端隐藏参数（scale_layer.x / promote_object_to_layer.mask_asset_id）
    sequence_planner(
        tool_call("crop_canvas", {"rect": {"x": 0.48, "y": 0.45, "width": 0.05, "height": 0.05}}),
        tool_call("scale_layer", {"layer_id": "base", "factor": 1.2, "x": 99.0}),
    )
    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    before = (await signed_in.get(url)).json()
    failed = await send(signed_in, sid, "把画布居中裁成1:1正方形")
    assert failed["status"] == "failed"
    assert "服务端保存的参数" in (failed["error"] or "")
    assert (await signed_in.get(url)).json()["document"] == before["document"]

    # 2) 超 8 步上限（2 步已成功 + 7 步修订 = 9 > 8）
    sequence_planner(
        tool_calls(
            ("set_layer_visible", {"layer_id": "background", "visible": False}),
            ("set_layer_visible", {"layer_id": "subject", "visible": False}),
            ("rotate_layer", {"angle": 15}),
        ),
        tool_calls(
            ("set_layer_visible", {"layer_id": "subject", "visible": True}),
            *[("rotate_layer", {"layer_id": "subject", "angle": i}) for i in range(1, 7)],
        ),
    )
    sid2 = (await open_session(signed_in, image=scene()))["id"]
    url2 = f"/api/sessions/{sid2}"
    await apply(signed_in, sid2, "split_layers")
    turn2 = await send(signed_in, sid2, "隐藏背景并旋转主体")
    assert (await signed_in.post(f"{url2}/messages/{turn2['id']}/confirm")).status_code == 200
    stopped2 = await settle(signed_in, sid2)
    assert stopped2["status"] == "failed"
    assert "超过 8 步" in (stopped2["error"] or "")

    # 3) INFRA 降级不得再次调用云端工具
    async def broken_provider(*args, **kwargs):
        raise ProviderError("上游生图服务超时不可用")

    monkeypatch.setattr(get_image_provider(), "edit", broken_provider)
    sequence_planner(
        tool_call("replace_region", {"layer_id": "base", "prompt": "把画面明显调亮"}),
        tool_call("replace_background", {"prompt": "更亮的背景"}),
    )
    sid3 = (await open_session(signed_in, image=scene()))["id"]
    await send(signed_in, sid3, "把画面明显调亮")
    stopped3 = await settle(signed_in, sid3)
    assert stopped3["status"] == "failed"
    assert "不能继续调用云端图像工具" in (stopped3["error"] or "")

    # 4) 带选区遮罩的 replace_region 遇 INFRA 保持 fail-closed（0 次重规划模型调用）
    planner4 = sequence_planner(
        tool_call("replace_region", {"layer_id": "base", "prompt": "把选中区域调亮"}),
        tool_call("adjust_image", {"layer_id": "base", "brightness": 0.35}),
    )
    sid4 = (await open_session(signed_in, image=scene()))["id"]
    s4 = (await signed_in.get(f"/api/sessions/{sid4}")).json()
    await select_canvas(signed_in, sid4, s4["revision"], points=[{"x": 0.5, "y": 0.5}])
    await send(signed_in, sid4, "把选中区域调亮")
    stopped4 = await settle(signed_in, sid4)
    assert stopped4["status"] == "failed"
    assert len(planner4.calls) == 1


async def test_semantic_replan_releases_db_lock_and_respects_concurrent_cancel(
    signed_in, monkeypatch
):
    """并发安全：语义恢复模型挂起期间不持有 AgentRun 行锁，并发取消不被语义确认卡覆盖。"""
    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    await apply(signed_in, sid, "split_layers")

    in_llm = asyncio.Event()
    release_llm = asyncio.Event()

    class BarrierPlanner:
        def __init__(self) -> None:
            self.calls = 0

        async def ainvoke(self, _messages):
            idx = self.calls
            self.calls += 1
            if idx == 0:
                return tool_calls(
                    ("replace_region", {"layer_id": "subject", "prompt": "把主体明显调亮"}),
                    ("rotate_layer", {"layer_id": "subject", "angle": 15}),
                )
            in_llm.set()
            await release_llm.wait()
            return tool_calls(
                ("adjust_image", {"layer_id": "subject", "brightness": 0.35}),
                ("rotate_layer", {"layer_id": "subject", "angle": 15}),
            )

    async def broken_provider(*args, **kwargs):
        raise ProviderError("上游生图服务超时不可用")

    barrier = BarrierPlanner()
    monkeypatch.setattr(get_image_provider(), "edit", broken_provider)
    monkeypatch.setattr("app.agent.graph.planner", lambda: barrier)

    turn = await send(signed_in, sid, "把主体调亮再旋转15度")
    msg_url = f"{url}/messages/{turn['id']}"
    confirmed = (await signed_in.post(f"{msg_url}/confirm")).json()
    rid = uuid.UUID(confirmed["steps"][0]["run_id"])

    worker_task = asyncio.create_task(run_tool({}, rid))
    await asyncio.wait_for(in_llm.wait(), timeout=5)

    # 数据库级实测：语义重规划模型挂起期间 AgentRun 行锁已释放
    async with SessionFactory() as probe_db:
        locked = await probe_db.scalar(
            select(AgentRun)
            .where(AgentRun.id == uuid.UUID(turn["id"]))
            .with_for_update(nowait=True)
        )
        assert locked is not None
        await probe_db.rollback()

    # 模型返回前用户并发取消
    cancel_resp = await asyncio.wait_for(signed_in.post(f"{msg_url}/cancel"), timeout=5)
    assert cancel_resp.status_code == 200

    release_llm.set()
    await asyncio.wait_for(worker_task, timeout=5)

    final_turn = (await signed_in.get(f"{url}/messages")).json()[-1]
    assert final_turn["status"] == "canceled"
    assert final_turn["revision_card"] is None


async def test_semantic_confirm_card_stale_callback_canvas_change_and_crash_redelivery(
    signed_in, sequence_planner, monkeypatch
):
    """陈旧回调不污染、确认前画布变化阻止执行、确认后崩溃重投幂等不重复写画布。"""
    # 1) 陈旧回调与重复重投不污染待确认语义卡，且确认前画布变化拦截执行
    sequence_planner(
        tool_calls(
            ("crop_canvas", {"rect": {"x": 0.48, "y": 0.45, "width": 0.05, "height": 0.05}}),
            ("rotate_layer", {"layer_id": "subject", "angle": 18}),
        ),
        tool_calls(
            ("crop_canvas", {"ratio": "1:1"}),
            ("rotate_layer", {"layer_id": "subject", "angle": 18}),
        ),
    )
    sid = (await open_session(signed_in, image=scene()))["id"]
    url = f"/api/sessions/{sid}"
    await apply(signed_in, sid, "split_layers")
    turn = await send(signed_in, sid, "居中裁成1:1再转18度")
    msg_url = f"{url}/messages/{turn['id']}"
    assert (await signed_in.post(f"{msg_url}/confirm")).status_code == 200
    pending = await settle(signed_in, sid)
    assert pending["status"] == "queued"

    # 取旧失败 run_id，重复投递 run_tool 与 continue_plan
    async with SessionFactory() as db:
        raw_turn = await db.get(AgentRun, uuid.UUID(turn["id"]))
        old_failed_rid = uuid.UUID(raw_turn.plan[0]["run_id"])
    runs_before = await _run_ids(sid)
    await run_tool({}, old_failed_rid)
    async with SessionFactory() as db:
        old_run = await db.get(ToolRun, old_failed_rid)
        await agent.continue_plan(db, old_run, failure_kind=FailureKind.NON_RECOVERABLE)
    assert (await signed_in.get(f"{url}/messages")).json()[-1] == pending
    assert await _run_ids(sid) == runs_before

    # 确认前画布被外部改动 -> /confirm 必须拒单并保持零新写入
    changed = await invoke(signed_in, sid, "rotate_layer", {"layer_id": "subject", "angle": 5})
    stopped = (await signed_in.post(f"{msg_url}/confirm")).json()
    assert stopped["status"] == "failed"
    assert "画布已变化" in (stopped["error"] or "")
    assert await _run_ids(sid) == runs_before | {uuid.UUID(changed["run"]["id"])}

    # 2) 确认后的语义步骤复用 1.1 崩溃重投幂等回执（_record 后崩溃，重投 0 重复写入并推进尾步）
    sid2 = (await open_session(signed_in, image=scene()))["id"]
    url2 = f"/api/sessions/{sid2}"
    await apply(signed_in, sid2, "split_layers")

    async def broken_provider(*args, **kwargs):
        raise ProviderError("上游生图服务超时不可用")

    monkeypatch.setattr(get_image_provider(), "edit", broken_provider)
    sequence_planner(
        tool_calls(
            ("replace_region", {"layer_id": "subject", "prompt": "把主体明显调亮"}),
            ("rotate_layer", {"layer_id": "subject", "angle": 15}),
        ),
        tool_calls(
            ("adjust_image", {"layer_id": "subject", "brightness": 0.35}),
            ("rotate_layer", {"layer_id": "subject", "angle": 15}),
        ),
    )
    turn2 = await send(signed_in, sid2, "把主体明显调亮再旋转15度")
    msg_url2 = f"{url2}/messages/{turn2['id']}"
    assert (await signed_in.post(f"{msg_url2}/confirm")).status_code == 200
    pending2 = await settle(signed_in, sid2)
    assert pending2["status"] == "queued"

    confirmed2 = (await signed_in.post(f"{msg_url2}/confirm")).json()
    adjust_rid = uuid.UUID(confirmed2["steps"][0]["run_id"])

    orig_record = tools._record
    crashed_once = False

    async def crash_after_record(db, run, result):
        nonlocal crashed_once
        await orig_record(db, run, result)
        if run.id == adjust_rid and not crashed_once:
            crashed_once = True
            raise _SimulatedCrash

    monkeypatch.setattr(tools, "_record", crash_after_record)
    with pytest.raises(_SimulatedCrash):
        await run_tool({}, adjust_rid)

    rev_after_crash = (await signed_in.get(url2)).json()["revision"]
    # 重投两次：首次核实回执收尾并推进 rotate_layer，第二次幂等零额外写入
    await run_tool({}, adjust_rid)
    await run_tool({}, adjust_rid)

    after2 = (await signed_in.get(url2)).json()
    assert after2["revision"] == rev_after_crash + 1
    assert layers(after2)["subject"]["transform"]["rotation"] == 15.0
    final2 = (await signed_in.get(f"{url2}/messages")).json()[-1]
    assert final2["status"] == "succeeded"
    assert [s["status"] for s in final2["steps"]] == ["succeeded", "succeeded"]
