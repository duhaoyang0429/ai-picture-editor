import logging
import uuid
from datetime import UTC, datetime

from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app import events
from app.layers import LayerDocument
from app.models import Asset, EditSession, ToolRun
from app.models.tool_run import RunStatus
from app.providers import ProviderError
from app.queue import enqueue
from app.services import assets, canvas_guard, runs, sessions
from app.tools import UnknownTool, spec_of
from app.tools.context import FailureKind, ToolError
from app.tools.receipt import build_success_receipt

TASK = "run_tool"

logger = logging.getLogger(__name__)


class InvalidParams(Exception):
    def __init__(self, message: str, *, fields: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.fields = fields


def validate(tool: str, params: dict) -> dict:
    """按工具自己的模型校验参数，界面与 Agent 走同一套规则。"""
    spec = spec_of(tool)
    try:
        return spec.params.model_validate(params).model_dump(mode="json")
    except ValidationError as exc:
        fields = tuple(dict.fromkeys(str(err["loc"][0]) for err in exc.errors() if err.get("loc")))
        raise InvalidParams(_first_error(exc), fields=fields) from exc


async def create_run(
    session: AsyncSession,
    user_id: uuid.UUID,
    tool: str,
    params: dict,
    session_id: uuid.UUID | None = None,
    *,
    commit: bool = True,
    dispatch_guard: dict | None = None,
) -> ToolRun:
    spec = spec_of(tool)
    if spec.session_required and session_id is None:
        raise InvalidParams("此工具需要在编辑会话中使用")
    validated = validate(tool, params)
    guard = None
    if spec.session_required and session_id and validated.get("artifact_ref") in (None, "canvas"):
        guard = dispatch_guard or await canvas_guard.snapshot(
            await sessions.load_fresh(session, session_id)
        )
    return await runs.create(
        session, user_id, tool, validated, session_id, commit=commit, canvas_guard=guard
    )


async def dispatch(
    session: AsyncSession,
    run: ToolRun,
    *,
    notify_plan: bool = True,
) -> FailureKind | None:
    if spec_of(run.tool).queued:
        await enqueue(TASK, run.id)
        return None
    failure_kind = await execute(session, run, notify_plan=notify_plan)
    await session.refresh(run)
    return failure_kind


async def submit(
    session: AsyncSession,
    user_id: uuid.UUID,
    tool: str,
    params: dict,
    session_id: uuid.UUID | None = None,
) -> ToolRun:
    run = await create_run(session, user_id, tool, params, session_id)
    await dispatch(session, run)
    return run


async def execute(
    session: AsyncSession,
    run: ToolRun,
    *,
    notify_plan: bool = True,
) -> FailureKind | None:
    """统一的执行外壳：执行权领取、重投恢复、状态流转与终态补偿集中在此。"""
    run_id = run.id
    async with runs.lease(run_id) as acquired:
        if not acquired:
            return None

        run = await runs.lock(session, run_id)
        if run.status.is_terminal:
            await session.commit()
            failure_kind = FailureKind(run.failure_kind) if run.failure_kind else None
            await events.publish(run_id, runs.snapshot(run))
            if notify_plan:
                from app.services import agent as agent_service

                await agent_service.continue_plan(session, run, failure_kind=failure_kind)
            return failure_kind

        if run.status is RunStatus.RUNNING:
            return await _recover_running(session, run, notify_plan=notify_plan)

        failure_kind: FailureKind | None = None
        tool_name = run.tool
        try:
            spec = spec_of(tool_name)
            run.retries = (run.retries or 0) + 1
            await runs.start(session, run)
            result = await spec.handler(session, run)
            await _record(session, run, result)
        except ProviderError as exc:
            failure_kind = FailureKind.INFRA
            await runs.finish(
                session,
                run,
                status=RunStatus.FAILED,
                error=str(exc),
                result=run.result,
                failure_kind=failure_kind,
            )
        except ToolError as exc:
            failure_kind = exc.kind
            await runs.finish(
                session,
                run,
                status=RunStatus.FAILED,
                error=str(exc),
                result=run.result,
                failure_kind=failure_kind,
            )
        except UnknownTool as exc:
            failure_kind = FailureKind.NON_RECOVERABLE
            await runs.finish(
                session,
                run,
                status=RunStatus.FAILED,
                error=str(exc),
                result=run.result,
                failure_kind=failure_kind,
            )
        except Exception:
            # _record 可能已经提交画布。未知结果不能作为允许重试的供应商错误。
            failure_kind = None
            logger.exception("工具执行异常 tool=%s run_id=%s", tool_name, run_id)
            await session.rollback()
            await session.refresh(run)
            await runs.finish(
                session,
                run,
                status=RunStatus.FAILED,
                error="执行结果未知，请核对画布",
                result=run.result,
                failure_kind=None,
            )
        else:
            await runs.finish(session, run, status=RunStatus.SUCCEEDED, result=result)

        if notify_plan:
            from app.services import agent as agent_service

            await agent_service.continue_plan(session, run, failure_kind=failure_kind)
        return failure_kind


async def _recover_running(
    session: AsyncSession,
    run: ToolRun,
    *,
    notify_plan: bool,
) -> FailureKind | None:
    """先前 worker 已领取但在提交终态前丢失控制流：核验持久化回执并安全收尾。"""
    verified, recovered = await _verified_result(session, run)
    if verified:
        await runs.finish(session, run, status=RunStatus.SUCCEEDED, result=recovered)
    else:
        await runs.finish(
            session,
            run,
            status=RunStatus.FAILED,
            error="执行结果未知，请核对画布",
            result=run.result,
            failure_kind=None,
        )
    if notify_plan:
        from app.services import agent as agent_service

        await agent_service.continue_plan(session, run, failure_kind=None)
    return None


async def verified_result(session: AsyncSession, run: ToolRun) -> tuple[bool, dict]:
    """核验 ToolRun 是否存在可信的持久化写入回执（兼容 recorded_at 与仅 EditHistory 恢复）。"""
    if run.recorded_at is not None:
        return True, dict(run.result or {})
    if run.session_id is not None:
        entry = await sessions.find_history_for_run(session, run.session_id, run.id)
        if entry is not None and isinstance(getattr(entry, "result", None), dict):
            recovered = {
                key: value
                for key, value in (entry.result or {}).items()
                if key not in {"current_asset_id", "revision"}
            }
            return True, recovered
    return False, {}


_verified_result = verified_result


async def _record(session: AsyncSession, run: ToolRun, result: dict) -> None:
    record = None
    if run.session_id is not None:
        try:
            if run.canvas_guard and (result.get("document") or result.get("adopt_asset_id")):
                record = await sessions.lock_canvas(session, run.session_id)
                if await canvas_guard.snapshot(record) != run.canvas_guard:
                    # 只上墙。完整文档留给显式确认，不能写入当前画布或截断重做历史。
                    result["deferred_edit"] = {
                        k: result.pop(k) for k in ("document", "adopt_asset_id") if k in result
                    }
                    result["canvas_conflict"] = "before_apply"
                    result.pop("receipt", None)
            else:
                record = await sessions.load_fresh(session, run.session_id)
        except sessions.SessionNotFound:
            record = None

    produced = await _assets(session, run.user_id, result.get("asset_ids", []))
    adopt_id = result.get("adopt_asset_id")
    current = next((asset for asset in produced if str(asset.id) == adopt_id), None)
    raw_document = result.get("document")
    document = LayerDocument.model_validate(raw_document) if raw_document else None

    if "receipt" not in result:
        result["receipt"] = await build_success_receipt(
            run,
            record,
            result,
            produced=produced,
            document=document,
            current=current,
        )

    run.result = dict(result)
    run.recorded_at = datetime.now(UTC)

    if record is None:
        await session.commit()
        return

    if result.get("canvas_conflict") == "before_apply":
        await sessions.attach_assets(session, record, produced)
        await session.commit()
        return

    if document is not None or current is not None:
        await sessions.apply_edit(
            session,
            record,
            run.tool,
            params=run.params,
            document=document,
            current=current,
            extra_assets=produced,
            result=result,
            run_id=run.id,
        )
        mask_id = (run.canvas_guard or {}).get("mask_asset_id")
        if mask_id and run.tool in {
            "replace_region",
            "erase_region",
            "split_layers",
            "promote_object_to_layer",
        }:
            from app.services import selections

            try:
                await selections.clear_consumed(record.id, mask_id)
            except Exception:
                # 文档已提交，修订号已使旧选区失效。清理故障不应把成功结果改为失败。
                logger.warning("清理已消费的选区失败 run_id=%s", run.id, exc_info=True)
        return

    if produced:
        await sessions.record_result(
            session, record, produced, run.tool, run.params, result, run_id=run.id
        )
        return

    await session.commit()


async def apply_saved_edit(session: AsyncSession, record: EditSession, run: ToolRun) -> None:
    """用户明确选择采用已生成的整份结果。由确认流程持有画布行锁并统一提交。"""
    result = dict(run.result or {})
    edit = result.pop("deferred_edit")
    result.pop("canvas_conflict")
    result.update(edit)
    produced = await _assets(session, run.user_id, result.get("asset_ids", []))
    current = next((a for a in produced if str(a.id) == edit.get("adopt_asset_id")), None)
    document = LayerDocument.model_validate(edit["document"]) if edit.get("document") else None
    if len(produced) != len(result.get("asset_ids", [])) or (not document and not current):
        raise InvalidParams("生成结果已不可用，请重新发起编辑。")
    result["receipt"] = await build_success_receipt(
        run, record, result, produced=produced, document=document, current=current
    )
    run.result = result
    await sessions.apply_edit(
        session,
        record,
        run.tool,
        params=run.params,
        document=document,
        current=current,
        result=result,
        run_id=run.id,
        commit=False,
    )


async def _assets(session: AsyncSession, user_id: uuid.UUID, ids: list) -> list[Asset]:
    result: list[Asset] = []
    for raw in ids:
        asset = await assets.get_for_user(session, user_id, uuid.UUID(raw))
        if asset is not None:
            result.append(asset)
    return result


def _first_error(exc: ValidationError) -> str:
    error = exc.errors()[0]
    field = ".".join(str(part) for part in error["loc"]) or "参数"
    return f"{field}：{error['msg']}"
