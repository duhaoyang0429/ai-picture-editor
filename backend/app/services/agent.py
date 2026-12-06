import logging
import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm.attributes import flag_modified

from app import agent
from app.agent import plan as plan_mod
from app.edits.split import already_split
from app.layers import Layer, LayerDocument, LayerKind
from app.models import AgentRun, EditSession, ToolRun
from app.models.tool_run import RunStatus
from app.services import assets, runs, selections, sessions, tools
from app.tools import spec_of
from app.tools.context import FailureKind

logger = logging.getLogger(__name__)

# 只带最近几轮：画布文档才是真正的长期状态，对话记忆只负责消解指代
_MEMORY_TURNS = 5
_MEMORY_CHARS = 120
# 默认停止，只有明确可由计划修复的失败类别才允许触发重规划
_REPLAN_KINDS = {FailureKind.TARGET_MISSING}
_LAYER_CREATORS = {"split_layers", "promote_object_to_layer"}


class TurnNotFound(Exception):
    pass


class CannotConfirm(Exception):
    pass


class CannotCancel(Exception):
    pass


class CannotRetry(Exception):
    pass


async def describe(session: AsyncSession, record: EditSession) -> str:
    """给规划模型的画布摘要，只给决策必需的事实。"""
    document = LayerDocument.model_validate(record.document)
    names = [_layer_name(layer) for layer in document.layers]
    parts = [
        f"画幅 {document.width}×{document.height}",
        f"图层 {len(document.layers)} 个，自下而上（{'、'.join(names)}）",
        "layer_id 填图层 id 或名字；不填则作用在选区下最上层图像，换背景作用在背景层",
        f"修订号 {record.revision}",
    ]

    current = await assets.get_for_user(session, record.user_id, record.current_asset_id)
    if current is not None:
        parts.append(f"当前图 {current.image_format}{'，含透明通道' if current.has_alpha else ''}")

    selected = await selections.get(record.id, record.revision)
    if selected:
        markers = selected.get("markers") or []
        where = f"已有选区，{len(markers)} 个标点" if markers else "已有笔刷选区"
        parts.append(f"{where}（选区只限定区域，不限定图层；与 layer_id 同时给出时取交集）")
    else:
        parts.append("当前无选区，区域工具会作用在整个图层")
    return "；".join(parts)


def _layer_name(layer: Layer) -> str:
    text = f"文字「{layer.text[:8]}」" if layer.kind is LayerKind.TEXT and layer.text else None
    name = f"{layer.id}={text or layer.name}"
    return name if layer.visible else f"{name}·隐藏"


async def memory_of(
    session: AsyncSession, record: EditSession, limit: int = _MEMORY_TURNS
) -> str:
    """最近几轮对话，用来理解“刚才那个”“再”之类的指代；更早的不带。"""
    result = await session.scalars(
        select(AgentRun)
        .where(AgentRun.session_id == record.id)
        .order_by(AgentRun.created_at.desc())
        .limit(limit)
    )
    turns = list(reversed(list(result)))
    if not turns:
        return ""

    lines: list[str] = []
    for turn in turns:
        lines.append(f"用户：{_clip(turn.goal)}")
        reply = _clip(turn.reply) if turn.reply else "（无回复）"
        if turn.status is RunStatus.FAILED:
            reply += "（执行失败）"
        lines.append(f"助手：{reply}")
    return "\n".join(lines)


def _clip(text: str, limit: int = _MEMORY_CHARS) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[:limit].rstrip() + "…"


async def respond(session: AsyncSession, record: EditSession, goal: str) -> AgentRun:
    """规划一轮指令并落库。多步计划先停住等确认，单步直接开跑。"""
    revision = record.revision
    reply, steps, error = "", [], None

    try:
        document = LayerDocument.model_validate(record.document)
        result = await agent.run(
            goal,
            await describe(session, record),
            await memory_of(session, record),
            document=document,
        )
        reply, steps, error = result.reply, result.plan, result.error
        if steps:
            steps = await _pin_selection(session, record, steps)
    except agent.PlannerUnavailable as exc:
        error = str(exc)
    except Exception:
        logger.exception("指令规划异常 session_id=%s", record.id)
        await session.rollback()
        error = "规划失败，请重试"

    if error:
        status = RunStatus.FAILED
    elif plan_mod.needs_confirm(steps):
        status = RunStatus.QUEUED
    elif steps:
        status = RunStatus.RUNNING
    else:
        status = RunStatus.SUCCEEDED

    turn = AgentRun(
        user_id=record.user_id,
        session_id=record.id,
        revision=revision,
        goal=goal,
        reply=reply,
        plan=steps,
        status=status,
        error=error,
    )
    session.add(turn)
    await session.commit()
    await session.refresh(turn)

    if turn.status is RunStatus.RUNNING:
        await _advance(session, turn)
    return turn


async def _pin_selection(
    session: AsyncSession, record: EditSession, steps: list[dict]
) -> list[dict]:
    """把当轮选区钉进每个需要遮罩的步骤。

    清除选区与修订号递增都发生在第一步之后，显式 id 才能让后续步骤共用同一块区域。
    """
    stored = await selections.get(record.id, record.revision)
    mask_asset_id = (stored or {}).get("mask_asset_id")
    if not mask_asset_id:
        return steps
    return _apply_mask(steps, mask_asset_id)


def _apply_mask(steps: list[dict], mask_asset_id: str) -> list[dict]:
    for step in steps:
        params = step["params"]
        if _wants_mask(step["tool"]) and not params.get("mask_asset_id"):
            step["params"] = {**params, "mask_asset_id": mask_asset_id}
    return steps


async def _inherit_selection(
    session: AsyncSession,
    record: EditSession,
    failed: dict,
    steps: list[dict],
    revised: list[dict],
) -> list[dict]:
    """重规划保留原步骤钉死的遮罩，避免选区被清除后退化成整层编辑。"""
    mask_asset_id = failed["params"].get("mask_asset_id") or next(
        (
            step["params"].get("mask_asset_id")
            for step in steps
            if step["params"].get("mask_asset_id")
        ),
        None,
    )
    if mask_asset_id:
        return _apply_mask(revised, mask_asset_id)
    return await _pin_selection(session, record, revised)


def _wants_mask(tool: str) -> bool:
    return "mask_asset_id" in spec_of(tool).params.model_fields


async def confirm(session: AsyncSession, record: EditSession, turn_id: uuid.UUID) -> AgentRun:
    turn = await _get(session, record, turn_id)
    steps = _copy(turn.plan)
    waiting = [step for step in steps if step["status"] == plan_mod.WAITING]
    if turn.status is not RunStatus.QUEUED and not waiting:
        raise CannotConfirm
    for step in waiting:
        step["status"] = plan_mod.PENDING
        step["approved"] = True
    turn.plan = steps
    turn.status = RunStatus.RUNNING
    _touch(turn)
    await session.commit()
    return await _advance(session, turn)


async def cancel(session: AsyncSession, record: EditSession, turn_id: uuid.UUID) -> AgentRun:
    turn = await _get(session, record, turn_id)
    if turn.status.is_terminal:
        raise CannotCancel
    turn.plan = plan_mod.cancel_remaining(_copy(turn.plan))
    await _cancel_queued_runs(session, turn.plan)
    _touch(turn)
    turn.status = RunStatus(plan_mod.settle(turn.plan))
    await session.commit()
    await session.refresh(turn)
    return turn


async def retry(session: AsyncSession, record: EditSession, turn_id: uuid.UUID) -> AgentRun:
    turn = await _get(session, record, turn_id)
    steps = _copy(turn.plan)
    failed = next((step for step in reversed(steps) if step["status"] == plan_mod.FAILED), None)
    if failed is None:
        raise CannotRetry
    failed["run_id"] = None
    failed["status"] = plan_mod.PENDING
    turn.plan = steps
    turn.status = RunStatus.RUNNING
    turn.error = None
    _touch(turn)
    await session.commit()
    return await _advance(session, turn)


async def continue_plan(
    session: AsyncSession, run: ToolRun, *, failure_kind: FailureKind | None = None
) -> None:
    """某一步结束后推进后续依赖，刷新后也能从已落库的计划接着跑。"""
    if run.session_id is None:
        return
    turn = await _turn_of_run(session, run)
    if turn is None:
        return

    steps = _copy(turn.plan)
    for step in steps:
        if step.get("run_id") == str(run.id):
            step["status"] = run.status.value
    turn.plan = steps
    _touch(turn)
    if run.status is RunStatus.FAILED and await _reflect(
        session, turn, run, steps, failure_kind
    ):
        return
    # 先不落库：同步的下一步（如翻转）跟这次一起提交，前端不会捞到「上一步完了、下一步还没开始」
    await _advance(session, turn)


async def turns_of(session: AsyncSession, record: EditSession, limit: int = 50) -> list[AgentRun]:
    result = await session.scalars(
        select(AgentRun)
        .where(AgentRun.session_id == record.id)
        .order_by(AgentRun.created_at)
        .limit(limit)
    )
    return list(result)


def _unique_layer_match(reference: str, document: LayerDocument) -> Layer | None:
    """仅当失败参数本身经去后缀/大小写归一化后在画布上唯一匹配某个图层时返回它。"""
    raw = reference.strip().strip("「」“”\"'")
    if not raw:
        return None
    candidates = {raw.removesuffix(suffix).strip().lower() for suffix in ("", "层", "图层")} - {""}
    matches = [
        layer
        for layer in document.layers
        if layer.id.lower() in candidates or layer.name.lower() in candidates
    ]
    return matches[0] if len(matches) == 1 else None


def _reject_replan(
    failed: dict,
    revised: list[dict],
    remaining: list[str],
    document: LayerDocument,
) -> str | None:
    """校验重规划是否守住原目标：拒绝换无关工具，也禁止无依据偷换目标图层。"""
    repaired_index = next(
        (idx for idx, step in enumerate(revised) if step["tool"] == failed["tool"]),
        None,
    )
    if repaired_index is None:
        return "修正方案偏离了原编辑目标，已停止执行。"

    prefix = revised[:repaired_index]
    repaired = revised[repaired_index]
    tail = revised[repaired_index + 1 :]

    if any(step["tool"] not in _LAYER_CREATORS for step in prefix):
        return "修正方案偏离了原编辑目标，已停止执行。"
    if any(step["tool"] == "split_layers" for step in prefix) and already_split(document):
        return "当前画布已拆层，无法确定这一步要修改的图层，请告诉我具体的图层名。"
    if len(tail) > len(remaining) or any(step["tool"] not in remaining for step in tail):
        return "修正方案包含了与原计划无关的操作，已停止执行。"

    if not prefix:
        old_layer = (failed["params"].get("layer_id") or "").strip()
        new_layer = (repaired["params"].get("layer_id") or "").strip()
        if old_layer:
            matched = _unique_layer_match(old_layer, document)
            if matched is None or not new_layer:
                return "无法确定这一步要修改的图层，请告诉我具体的图层名。"
            if new_layer.lower() not in {matched.id.lower(), matched.name.lower()}:
                return "修正方案偏离了原来的目标图层，已停止执行。"
            repaired["params"] = {**repaired["params"], "layer_id": matched.id}
    return None


async def _stop_on_failure(
    session: AsyncSession,
    turn: AgentRun,
    steps: list[dict],
    error: str,
    reply: str | None = None,
) -> bool:
    steps = plan_mod.cancel_remaining(steps)
    turn.plan = steps
    if reply is not None:
        turn.reply = reply
    turn.error = error
    turn.status = RunStatus(plan_mod.settle(steps))
    _touch(turn)
    await session.commit()
    await session.refresh(turn)
    return True


async def _reflect(
    session: AsyncSession,
    turn: AgentRun,
    run: ToolRun,
    steps: list[dict],
    failure_kind: FailureKind | None,
) -> bool:
    """失败后仅对明确可恢复的错误自动重规划一次；返回是否已接管本次推进。"""
    error = run.error or "执行失败，请重试"
    if any(step.get("replanned") for step in steps) or failure_kind not in _REPLAN_KINDS:
        return await _stop_on_failure(session, turn, steps, error)

    failed = next((step for step in steps if step.get("run_id") == str(run.id)), None)
    if failed is None:
        return False
    try:
        record = await sessions.load(session, turn.session_id)
    except sessions.SessionNotFound:
        return False

    remaining = [step["tool"] for step in steps if step["status"] == plan_mod.PENDING]
    try:
        reply, revised = await agent.revise(
            turn.goal,
            await describe(session, record),
            await memory_of(session, record),
            failed,
            error,
            remaining,
        )
    except Exception:
        logger.exception("自动重规划异常 turn_id=%s", turn.id)
        return await _stop_on_failure(session, turn, steps, error)

    failed["replanned"] = True
    if not revised:
        return await _stop_on_failure(session, turn, steps, error, reply=reply)

    document = LayerDocument.model_validate(record.document)
    rejection = _reject_replan(failed, revised, remaining, document)
    if rejection is not None:
        return await _stop_on_failure(
            session, turn, steps, f"{error}。{rejection}", reply=rejection
        )

    revised = await _inherit_selection(session, record, failed, steps, revised)
    steps = plan_mod.supersede_replaced(steps, failed["id"])
    turn.plan = steps + revised
    turn.reply = f"上一步没有成功，已重新规划。{reply}"
    turn.error = None
    turn.status = RunStatus.QUEUED if plan_mod.needs_confirm(revised) else RunStatus.RUNNING
    _touch(turn)
    await session.commit()
    if turn.status is RunStatus.RUNNING:
        await _advance(session, turn)
    return True


async def _advance(session: AsyncSession, turn: AgentRun) -> AgentRun:
    steps = _copy(turn.plan)
    progressed = True
    while progressed:
        progressed = False
        for step in plan_mod.ready(steps):
            if spec_of(step["tool"]).needs_approval and not step.get("approved"):
                step["status"] = plan_mod.WAITING
                continue
            run = await tools.create_run(
                session, turn.user_id, step["tool"], step["params"], turn.session_id
            )
            step["run_id"] = str(run.id)
            step["status"] = run.status.value
            turn.plan = steps
            turn.status = RunStatus.RUNNING
            _touch(turn)
            await session.commit()

            failure_kind = await tools.dispatch(session, run, notify_plan=False)
            step["status"] = run.status.value
            turn.plan = steps
            _touch(turn)
            await session.commit()

            if run.status is RunStatus.FAILED and await _reflect(
                session, turn, run, steps, failure_kind
            ):
                await session.refresh(turn)
                return turn
            progressed = run.status is RunStatus.SUCCEEDED

    turn.plan = steps
    turn.status = RunStatus(plan_mod.settle(steps))
    waiting = any(step["status"] == plan_mod.WAITING for step in steps)
    if turn.status is RunStatus.QUEUED and waiting:
        turn.reply = turn.reply or "下一步需要确认后再执行。"
    _touch(turn)
    await session.commit()
    await session.refresh(turn)
    return turn


async def _cancel_queued_runs(session: AsyncSession, steps: list[dict]) -> None:
    for step in steps:
        if not step.get("run_id") or step["status"] != plan_mod.QUEUED:
            continue
        run = await session.get(ToolRun, uuid.UUID(step["run_id"]))
        if run is None or run.status is not RunStatus.QUEUED:
            continue
        await runs.finish(session, run, status=RunStatus.CANCELED, error="已取消")
        step["status"] = plan_mod.CANCELED


async def _get(session: AsyncSession, record: EditSession, turn_id: uuid.UUID) -> AgentRun:
    turn = await session.scalar(
        select(AgentRun).where(AgentRun.id == turn_id, AgentRun.session_id == record.id)
    )
    if turn is None:
        raise TurnNotFound
    return turn


async def _turn_of_run(session: AsyncSession, run: ToolRun) -> AgentRun | None:
    turns = await session.scalars(
        select(AgentRun)
        .where(AgentRun.session_id == run.session_id)
        .order_by(AgentRun.created_at.desc())
        .limit(20)
    )
    run_id = str(run.id)
    for turn in turns:
        if any(step.get("run_id") == run_id for step in turn.plan):
            return turn
    return None


def _copy(steps: list) -> list[dict]:
    return [dict(step) for step in steps]


def _touch(turn: AgentRun) -> None:
    flag_modified(turn, "plan")
