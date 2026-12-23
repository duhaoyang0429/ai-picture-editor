import hashlib
import logging
import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm.attributes import flag_modified

from app import agent, events
from app.agent import plan as plan_mod
from app.agent import reflection
from app.agent.graph import spoken
from app.layers import Layer, LayerDocument, LayerKind
from app.models import AgentRun, EditSession, ToolRun
from app.models.tool_run import RunStatus
from app.services import assets, goal_agent, runs, selections, sessions, tools
from app.tools import spec_of
from app.tools.context import FailureKind

logger = logging.getLogger(__name__)

# 只带最近几轮：画布文档才是真正的长期状态，对话记忆只负责消解指代
_MEMORY_TURNS = 5
_MEMORY_CHARS = 120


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
) -> list[tuple[str, str]]:
    """最近几轮对话（user, assistant），用来理解“刚才那个”“再”之类的指代；更早的不带。"""
    result = await session.scalars(
        select(AgentRun)
        .where(AgentRun.session_id == record.id)
        .order_by(AgentRun.created_at.desc())
        .limit(limit)
    )
    turns = list(reversed(list(result)))
    if not turns:
        return []

    history: list[tuple[str, str]] = []
    for turn in turns:
        reply = _clip(turn.reply) if turn.reply else "（无回复）"
        if turn.status is RunStatus.FAILED:
            reply += "（执行失败）"
        history.append((_clip(turn.goal), reply))
    return history


def _clip(text: str, limit: int = _MEMORY_CHARS) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[:limit].rstrip() + "…"


async def respond(session: AsyncSession, record: EditSession, goal: str) -> AgentRun:
    """规划一轮指令并落库。多步计划先停住等确认，单步直接开跑。"""
    revision = record.revision
    reply, steps, error = "", [], None

    try:
        document = LayerDocument.model_validate(record.document)
        context = await describe(session, record)
        history = await memory_of(session, record)
        await session.commit()
        result = await agent.run(
            goal,
            context,
            history,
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


async def respond_multimodal(
    session: AsyncSession, record: EditSession, goal: str, **kwargs
) -> AgentRun:
    """多模态目标驱动模式入口，直接委托至独立状态机服务，保持旧 respond 零改动。"""
    return await goal_agent.respond_multimodal(session, record, goal, **kwargs)


async def confirm(
    session: AsyncSession,
    record: EditSession,
    turn_id: uuid.UUID,
    *,
    extra_tool_calls: int = 0,
    extra_image_calls: int = 0,
    extra_revisions: int = 0,
    confirm_token: str | None = None,
) -> AgentRun:
    turn = await _get(session, record, turn_id)
    if getattr(turn, "goal_state", None) is not None:
        return await goal_agent.confirm_goal_turn(
            session,
            record,
            turn,
            extra_tool_calls=extra_tool_calls,
            extra_image_calls=extra_image_calls,
            extra_revisions=extra_revisions,
            confirm_token=confirm_token,
        )
    steps = _copy(turn.plan)
    waiting = [step for step in steps if step["status"] == plan_mod.WAITING]
    if turn.status is not RunStatus.QUEUED and not waiting:
        raise CannotConfirm
    for step in steps:
        if step["status"] == plan_mod.PENDING and step.get("recovery_canvas"):
            await session.refresh(record)
            if step["recovery_canvas"] != _canvas_key(
                LayerDocument.model_validate(record.document)
            ):
                step["status"] = plan_mod.FAILED
                error = "确认前画布已变化，请核对目标后重新发起编辑。"
                await _stop_on_failure(session, turn, steps, error, reply=error)
                return turn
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
    if getattr(turn, "goal_state", None) is not None:
        return await goal_agent.cancel_goal_turn(session, record, turn)
    if turn.status.is_terminal:
        raise CannotCancel
    steps = plan_mod.cancel_remaining(_copy(turn.plan))
    canceled_runs = await _sync_or_cancel_runs(session, steps)
    has_cancel_effect = any(
        not step.get("superseded")
        and (step["status"] == plan_mod.CANCELED or step.get("cancel_requested"))
        for step in steps
    )
    if not has_cancel_effect:
        await session.rollback()
        raise CannotCancel

    turn.plan = steps
    _touch(turn)
    turn.status = RunStatus(plan_mod.settle(steps))
    await session.commit()
    for canceled_run in canceled_runs:
        await events.publish(canceled_run.id, runs.snapshot(canceled_run))
    await session.refresh(turn)
    return turn


async def _retry_candidate(
    session: AsyncSession, record: EditSession, turn: AgentRun
) -> tuple[list[dict], dict, ToolRun] | None:
    """后端唯一重试资格判定：HTTP /retry 与 TurnOut.can_retry 共用，避免前后端规则漂移。"""
    if turn.status is not RunStatus.FAILED:
        return None
    steps = _copy(turn.plan)
    failed = next(
        (s for s in steps if not s.get("superseded") and s["status"] == plan_mod.FAILED),
        None,
    )
    if not failed or not failed.get("run_id"):
        return None
    try:
        run_uuid = uuid.UUID(str(failed["run_id"]))
    except ValueError:
        return None
    run = await session.get(ToolRun, run_uuid, populate_existing=True)
    if run is None:
        return None
    # 工具写入后异常回滚可能让同 session 的 record 过期，异步上下文必须先显式刷新
    await session.refresh(record)
    if (
        run.session_id != record.id
        or run.user_id != turn.user_id
        or run.status is not RunStatus.FAILED
        or run.result
        or run.tool != failed["tool"]
        or run.params != failed["params"]
    ):
        return None

    # 明确的供应商异常允许用户重试。确定性缺层须看到原 ID 重新出现。
    # 无分类的旧失败记录不能证明写入未发生。
    kind = failed.get("failure_kind")
    if kind == FailureKind.TARGET_MISSING:
        doc = LayerDocument.model_validate(record.document)
        if not any(layer.id == run.params.get("layer_id") for layer in doc.layers):
            return None
    elif kind != FailureKind.INFRA:
        return None
    return steps, failed, run


async def can_retry_turn(session: AsyncSession, record: EditSession, turn: AgentRun) -> bool:
    return await _retry_candidate(session, record, turn) is not None


async def retry(session: AsyncSession, record: EditSession, turn_id: uuid.UUID) -> AgentRun:
    turn = await _get(session, record, turn_id)
    candidate = await _retry_candidate(session, record, turn)
    if candidate is None:
        raise CannotRetry
    steps, failed, _run = candidate

    # 只恢复因本次失败而未执行的尾步，不复活用户主动取消的步骤。
    for step in steps:
        if step.pop("blocked_by", None) == failed["run_id"] and not step.get("superseded"):
            step["status"] = plan_mod.PENDING
    failed.pop("failure_kind", None)
    failed["run_id"] = None
    failed["status"] = plan_mod.PENDING
    turn.plan = steps
    turn.status = RunStatus.RUNNING
    turn.error = None
    if getattr(turn, "goal_state", None) is not None:
        from app.agent.budget import start_execution_clock
        from app.agent.goal_state import dump_goal_state, load_goal_state

        state = load_goal_state(turn.goal_state)
        assert state is not None
        state.phase = "running"
        start_execution_clock(state)
        turn.goal_state = dump_goal_state(state)
        flag_modified(turn, "goal_state")
        _touch(turn)
        await session.commit()
        return await goal_agent.advance_goal_turn(session, turn)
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
    if turn is None or turn.status is not RunStatus.RUNNING:
        return
    if getattr(turn, "goal_state", None) is not None:
        await goal_agent.continue_goal_plan(session, turn, run, failure_kind=failure_kind)
        return

    steps = _copy(turn.plan)
    step = next((s for s in steps if s.get("run_id") == str(run.id)), None)
    if (
        step is None
        or step.get("superseded")
        or step["status"] not in {plan_mod.QUEUED, plan_mod.RUNNING}
    ):
        return
    # 只消费当前执行记录的终态。旧回调不能替用户确认，也不能改写修订计划。
    await session.refresh(run)
    if not run.status.is_terminal or run.tool != step["tool"] or run.user_id != turn.user_id:
        return
    if failure_kind is None and run.failure_kind:
        failure_kind = FailureKind(run.failure_kind)

    if (
        step.get("cancel_requested")
        or run.status is RunStatus.CANCELED
        or any(s["status"] == plan_mod.CANCELED and not s.get("superseded") for s in steps)
    ):
        step["status"] = (
            plan_mod.CANCELED
            if (
                run.status is RunStatus.CANCELED
                or (run.status is RunStatus.FAILED and step.get("cancel_requested"))
            )
            else run.status.value
        )
        steps = plan_mod.cancel_remaining(steps)
        turn.plan = steps
        turn.status = RunStatus(plan_mod.settle(steps))
        _touch(turn)
        await session.commit()
        return

    if (run.result or {}).get("canvas_conflict") == "before_apply":
        step["status"] = plan_mod.FAILED
        await _stop_on_failure(session, turn, steps, "画布已变化，结果未自动应用，请核对图片墙。")
        return
    if run.status is RunStatus.FAILED:
        await _reflect(session, turn, run, failure_kind)
        return

    step["status"] = run.status.value
    turn.plan = steps
    _touch(turn)
    # 先 flush 不提交：同步下一步跟这次一起落库，前端不会看到中间断层
    await session.flush()
    await _advance(session, turn)


async def turns_of(session: AsyncSession, record: EditSession, limit: int = 50) -> list[AgentRun]:
    result = await session.scalars(
        select(AgentRun)
        .where(AgentRun.session_id == record.id)
        .order_by(AgentRun.created_at)
        .limit(limit)
    )
    return list(result)


async def _stop_on_failure(
    session: AsyncSession,
    turn: AgentRun,
    steps: list[dict],
    error: str,
    reply: str | None = None,
) -> bool:
    failed = next(
        (s for s in steps if s["status"] == plan_mod.FAILED and not s.get("superseded")), None
    )
    if failed and failed.get("run_id"):
        for step in steps:
            if step["status"] in {plan_mod.PENDING, plan_mod.WAITING}:
                step["blocked_by"] = failed["run_id"]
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


def _canvas_key(document: LayerDocument) -> str:
    # undo/redo 可复用修订号。按实际图层文档核对等待确认期间的画布。
    return hashlib.sha256(document.model_dump_json().encode()).hexdigest()


async def _reflect(
    session: AsyncSession,
    turn: AgentRun,
    run: ToolRun,
    failure_kind: FailureKind | None,
) -> bool:
    """失败后仅对明确可恢复的错误自动重规划一次；调用模型前释放行锁，返回后重新加锁核对并发取消。"""
    turn_id = turn.id
    run_id_str = str(run.id)
    error = run.error or "执行失败，请重试"
    steps = _copy(turn.plan)
    failed = next((step for step in steps if step.get("run_id") == run_id_str), None)
    if (
        failed is None
        or failed.get("superseded")
        or failed["status"] not in {plan_mod.QUEUED, plan_mod.RUNNING}
    ):
        await session.commit()
        return False

    if failed.get("cancel_requested"):
        failed["status"] = plan_mod.CANCELED
        steps = plan_mod.cancel_remaining(steps)
        turn.plan = steps
        turn.status = RunStatus(plan_mod.settle(steps))
        _touch(turn)
        await session.commit()
        return True

    if (
        run.result
        or any(step.get("replanned") for step in steps)
        or any(s["status"] == plan_mod.CANCELED and not s.get("superseded") for s in steps)
    ):
        failed["status"] = plan_mod.FAILED
        failed["failure_kind"] = failure_kind
        return await _stop_on_failure(session, turn, steps, error)

    in_fast_kinds = failure_kind in reflection.REPLAN_KINDS
    if not in_fast_kinds and (
        not reflection.SEMANTIC_CONFIRM_ENABLED
        or failure_kind not in reflection.SEMANTIC_REPLAN_KINDS
    ):
        failed["status"] = plan_mod.FAILED
        failed["failure_kind"] = failure_kind
        return await _stop_on_failure(session, turn, steps, error)

    try:
        record = await sessions.load_fresh(session, turn.session_id)
    except sessions.SessionNotFound:
        failed["status"] = plan_mod.FAILED
        failed["failure_kind"] = failure_kind
        return await _stop_on_failure(session, turn, steps, error)

    remaining_snapshot = [
        dict(s)
        for s in steps
        if s["status"] in {plan_mod.PENDING, plan_mod.WAITING} and not s.get("superseded")
    ]
    pre_document = LayerDocument.model_validate(record.document)
    semantic_eligible = reflection.can_enter_semantic_channel(
        failure_kind,
        failed,
        remaining_snapshot,
        pre_document,
        error=error,
        goal=turn.goal,
    )
    if not in_fast_kinds and not semantic_eligible:
        failed["status"] = plan_mod.FAILED
        failed["failure_kind"] = failure_kind
        return await _stop_on_failure(session, turn, steps, error)

    remaining_tools = [s["tool"] for s in remaining_snapshot]
    goal = turn.goal
    context = await describe(session, record)
    history = await memory_of(session, record)
    failed_snapshot = dict(failed)
    semantic_notice = (
        reflection.semantic_revise_notice(
            goal,
            failed_snapshot,
            error,
            remaining_snapshot,
            failure_kind=failure_kind,
        )
        if semantic_eligible
        else None
    )
    # 释放 AgentRun 行锁与数据库事务后再请求规划模型；若此时崩溃，重投仍可从 running/queued 步骤恢复
    await session.commit()

    replan_failed = False
    reply, revised = "", []
    try:
        if semantic_notice is not None:
            reply, revised = await agent.revise(
                goal,
                context,
                history,
                failed_snapshot,
                error,
                remaining_tools,
                notice=semantic_notice,
            )
        else:
            reply, revised = await agent.revise(
                goal,
                context,
                history,
                failed_snapshot,
                error,
                remaining_tools,
            )
    except Exception:
        logger.exception("自动重规划异常 turn_id=%s", turn_id)
        replan_failed = True

    locked = await _lock_turn(session, turn_id)
    if locked is None:
        return True
    turn = locked
    steps = _copy(turn.plan)
    failed = next((step for step in steps if step.get("run_id") == run_id_str), None)
    if (
        failed is None
        or failed.get("superseded")
        or failed["status"] not in {plan_mod.QUEUED, plan_mod.RUNNING}
    ):
        await session.commit()
        return True

    if (
        turn.status is not RunStatus.RUNNING
        or failed.get("cancel_requested")
        or any(s["status"] == plan_mod.CANCELED and not s.get("superseded") for s in steps)
    ):
        failed["status"] = plan_mod.CANCELED
        steps = plan_mod.cancel_remaining(steps)
        turn.plan = steps
        turn.status = RunStatus(plan_mod.settle(steps))
        _touch(turn)
        await session.commit()
        await session.refresh(turn)
        return True

    failed["status"] = plan_mod.FAILED
    failed["failure_kind"] = failure_kind
    if replan_failed or any(step.get("replanned") for step in steps):
        return await _stop_on_failure(session, turn, steps, error)

    failed["replanned"] = True
    if not revised:
        return await _stop_on_failure(session, turn, steps, error, reply=reply)

    try:
        record = await sessions.load_fresh(session, turn.session_id)
    except sessions.SessionNotFound:
        return await _stop_on_failure(session, turn, steps, error)

    remaining = [
        s
        for s in steps
        if s["status"] in {plan_mod.PENDING, plan_mod.WAITING} and not s.get("superseded")
    ]
    document = LayerDocument.model_validate(record.document)
    original_pending = [failed, *remaining]

    # Tier 1：确定性快路径（完全沿用 1.1 轮 B 行为，零退化）
    rejection: str | None = None
    if failure_kind in reflection.REPLAN_KINDS:
        det_revised = _copy(revised)
        rejection = reflection.check_runtime_replan(
            failed, det_revised, remaining, document, goal=turn.goal
        )
        if rejection is None:
            det_revised = await _inherit_selection(session, record, failed, steps, det_revised)
            needs_card = plan_mod.needs_confirm(det_revised)
            if needs_card:
                det_revised[0]["recovery_canvas"] = _canvas_key(document)
                det_revised[0]["recovery_mode"] = "deterministic"
                det_revised[0]["recovery_diff"] = reflection.build_revision_diff(
                    original_pending,
                    det_revised,
                    mode="deterministic",
                    document=document,
                    failure_kind=failure_kind,
                    failure_reason=error,
                )
            steps = plan_mod.supersede_replaced(steps, failed["id"])
            turn.plan = steps + det_revised
            turn.reply = f"上一步没有成功，已重新规划。{spoken('', det_revised)}"
            turn.error = None
            turn.status = RunStatus.QUEUED if needs_card else RunStatus.RUNNING
            _touch(turn)
            await session.commit()
            if turn.status is RunStatus.RUNNING:
                await _advance(session, turn)
            return True

    # Tier 2：受控语义确认卡通道（仅在超出确定性可解域且通过 Schema/安全校验时挂起待用户确认）
    if not reflection.can_enter_semantic_channel(
        failure_kind, failed, remaining, document, error=error, goal=turn.goal
    ):
        reason = rejection or "当前失败不支持自动语义重规划，已停止执行。"
        return await _stop_on_failure(session, turn, steps, f"{error}。{reason}", reply=reason)

    succeeded_count = sum(
        1 for s in steps if not s.get("superseded") and s["status"] == plan_mod.SUCCEEDED
    )
    sem_rejection = reflection.validate_semantic_replan(
        failed,
        revised,
        remaining,
        document,
        failure_kind=failure_kind,
        goal=turn.goal,
        succeeded_count=succeeded_count,
    )
    if sem_rejection is not None:
        return await _stop_on_failure(
            session, turn, steps, f"{error}。{sem_rejection}", reply=sem_rejection
        )

    revised = await _inherit_selection(session, record, failed, steps, revised)
    diff = reflection.build_revision_diff(
        original_pending,
        revised,
        mode="semantic_confirm",
        document=document,
        failure_kind=failure_kind,
        failure_reason=error,
    )
    revised[0]["recovery_canvas"] = _canvas_key(document)
    revised[0]["recovery_mode"] = "semantic_confirm"
    revised[0]["recovery_diff"] = diff
    steps = plan_mod.supersede_replaced(steps, failed["id"])
    turn.plan = steps + revised
    turn.reply = reflection.format_revision_reply(diff, revised)
    turn.error = None
    # fail-closed 默认：语义修订一律以待确认状态挂起（含单步），未确认绝不自动执行
    turn.status = RunStatus.QUEUED
    _touch(turn)
    await session.commit()
    return True


async def _advance(session: AsyncSession, turn: AgentRun) -> AgentRun:
    turn_id = turn.id
    while True:
        locked = await _lock_turn(session, turn_id)
        if locked is None:
            return turn
        turn = locked
        if turn.status is not RunStatus.RUNNING:
            await session.commit()
            await session.refresh(turn)
            return turn

        steps = _copy(turn.plan)
        next_step: dict | None = None
        for candidate in plan_mod.ready(steps):
            if spec_of(candidate["tool"]).needs_approval and not candidate.get("approved"):
                candidate["status"] = plan_mod.WAITING
                continue
            next_step = candidate
            break

        if next_step is None:
            turn.plan = steps
            turn.status = RunStatus(plan_mod.settle(steps))
            waiting = any(step["status"] == plan_mod.WAITING for step in steps)
            if turn.status is RunStatus.QUEUED and waiting:
                turn.reply = turn.reply or "下一步需要确认后再执行。"
            _touch(turn)
            await session.commit()
            await session.refresh(turn)
            return turn

        run = await tools.create_run(
            session,
            turn.user_id,
            next_step["tool"],
            next_step["params"],
            turn.session_id,
            commit=False,
        )
        run_id_str = str(run.id)
        next_step["run_id"] = run_id_str
        next_step["status"] = run.status.value
        turn.plan = steps
        turn.status = RunStatus.RUNNING
        _touch(turn)
        await session.commit()
        await session.refresh(run)

        is_queued = spec_of(next_step["tool"]).queued
        failure_kind = await tools.dispatch(session, run, notify_plan=False)
        if is_queued:
            # 队列已接手该步骤。重新读取最新计划，不能用派发前的旧快照覆盖快 worker 回调或并发取消。
            locked = await _lock_turn(session, turn_id)
            if locked is None:
                return turn
            turn = locked
            if turn.status is not RunStatus.RUNNING:
                await session.commit()
                await session.refresh(turn)
                return turn
            fresh_queued = _copy(turn.plan)
            has_other_ready = any(
                not (spec_of(s["tool"]).needs_approval and not s.get("approved"))
                for s in plan_mod.ready(fresh_queued)
            )
            if has_other_ready:
                continue
            await session.commit()
            await session.refresh(turn)
            return turn

        # 同步工具返回后重新加锁读取最新计划，避免用派发前的旧副本覆盖执行期间到达的取消请求。
        locked = await _lock_turn(session, turn_id)
        if locked is None:
            return turn
        turn = locked
        await session.refresh(run)
        if failure_kind is None and run.failure_kind:
            failure_kind = FailureKind(run.failure_kind)

        fresh = _copy(turn.plan)
        current = next((s for s in fresh if s.get("run_id") == run_id_str), None)
        if (
            current is None
            or current.get("superseded")
            or current["status"] not in {plan_mod.QUEUED, plan_mod.RUNNING}
        ):
            await session.commit()
            await session.refresh(turn)
            return turn

        if (
            current.get("cancel_requested")
            or turn.status is RunStatus.CANCELED
            or run.status is RunStatus.CANCELED
            or any(s["status"] == plan_mod.CANCELED and not s.get("superseded") for s in fresh)
        ):
            current["status"] = (
                plan_mod.CANCELED
                if (
                    run.status is RunStatus.CANCELED
                    or (run.status is RunStatus.FAILED and current.get("cancel_requested"))
                )
                else run.status.value
            )
            fresh = plan_mod.cancel_remaining(fresh)
            turn.plan = fresh
            turn.status = RunStatus(plan_mod.settle(fresh))
            _touch(turn)
            await session.commit()
            await session.refresh(turn)
            return turn

        if (run.result or {}).get("canvas_conflict") == "before_apply":
            current["status"] = plan_mod.FAILED
            await _stop_on_failure(
                session, turn, fresh, "画布已变化，结果未自动应用，请核对图片墙。"
            )
            return turn
        if run.status is RunStatus.FAILED:
            await _reflect(session, turn, run, failure_kind)
            await session.refresh(turn)
            return turn

        current["status"] = run.status.value
        turn.plan = fresh
        _touch(turn)
        await session.commit()
        if run.status is not RunStatus.SUCCEEDED:
            await session.refresh(turn)
            return turn


async def _sync_or_cancel_runs(session: AsyncSession, steps: list[dict]) -> list[ToolRun]:
    canceled: list[ToolRun] = []
    for step in steps:
        if step.get("superseded") or not step.get("run_id"):
            continue
        if step["status"] not in {plan_mod.QUEUED, plan_mod.RUNNING}:
            continue
        try:
            run = await runs.lock(session, uuid.UUID(step["run_id"]))
        except runs.RunNotFound:
            continue
        if run.status is RunStatus.QUEUED:
            await runs.finish(
                session, run, status=RunStatus.CANCELED, error="已取消", commit=False
            )
            step["status"] = plan_mod.CANCELED
            canceled.append(run)
        elif run.status is RunStatus.RUNNING:
            # Worker 已领取时无法撤回在途写入，同步真实运行态并禁止失败后开启新的修订。
            step["status"] = plan_mod.RUNNING
            step["cancel_requested"] = True
        elif run.status is RunStatus.FAILED:
            step["status"] = plan_mod.CANCELED
            step["cancel_requested"] = True
        elif run.status.is_terminal:
            step["status"] = run.status.value
    return canceled


async def _lock_turn(session: AsyncSession, turn_id: uuid.UUID) -> AgentRun | None:
    return await session.scalar(
        select(AgentRun)
        .where(AgentRun.id == turn_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )


async def _get(session: AsyncSession, record: EditSession, turn_id: uuid.UUID) -> AgentRun:
    turn = await session.scalar(
        select(AgentRun)
        .where(AgentRun.id == turn_id, AgentRun.session_id == record.id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    if turn is None:
        raise TurnNotFound
    return turn


async def _turn_of_run(session: AsyncSession, run: ToolRun) -> AgentRun | None:
    return await session.scalar(
        select(AgentRun)
        .where(
            AgentRun.session_id == run.session_id,
            AgentRun.plan.contains([{"run_id": str(run.id)}]),
        )
        .with_for_update()
        .execution_options(populate_existing=True)
    )


def _copy(steps: list) -> list[dict]:
    return [dict(step) for step in steps]


def _touch(turn: AgentRun) -> None:
    flag_modified(turn, "plan")
