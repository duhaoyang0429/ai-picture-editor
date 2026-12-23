import enum
import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from app import storage
from app.edits.render import WHITE, flatten
from app.layers import LayerDocument
from app.models import EditSession, ToolRun
from app.services import assets, sessions


class FailureKind(enum.StrEnum):
    """工具执行失败归类：默认不触发重规划，只有明确可由计划修复的类别才放行。"""

    INFRA = "infra"
    USER_ACTION = "user_action"
    TARGET_MISSING = "target_missing"
    NON_RECOVERABLE = "non_recoverable"


class ToolError(Exception):
    """可直接展示给用户的工具失败。"""

    kind: FailureKind = FailureKind.NON_RECOVERABLE

    def __init__(self, message: str, *, kind: FailureKind | None = None) -> None:
        super().__init__(message)
        if kind is not None:
            self.kind = kind


class TargetLayerMissing(ToolError):
    """工具无法解析目标图层。"""

    kind = FailureKind.TARGET_MISSING


class UserActionRequired(ToolError):
    """需要用户重新选择或补齐操作，不能由模型擅自重规划替代。"""

    kind = FailureKind.USER_ACTION


async def require_session(session: AsyncSession, run: ToolRun) -> EditSession:
    if run.session_id is None:
        raise ToolError("此工具需要在编辑会话中使用")
    try:
        if not run.canvas_guard:
            return await sessions.load(session, run.session_id)
        from app.services import canvas_guard

        record = await sessions.load_fresh(session, run.session_id)
        if await canvas_guard.snapshot(record) != run.canvas_guard:
            # 点名图层已经消失时，保留旧 Agent 的缺层重规划入口。此处仍未调用工具。
            layer_id = run.params.get("layer_id")
            if layer_id and not any(
                layer_id in (layer["id"], layer["name"]) for layer in record.document["layers"]
            ):
                raise TargetLayerMissing(f"图层不存在：{layer_id}")
            run.result = {"canvas_conflict": "before_execution"}
            raise UserActionRequired("排队期间画布或选区已变化，未执行本次操作。")
        return record
    except sessions.SessionNotFound as exc:
        raise ToolError("会话不存在") from exc


def document_of(record: EditSession) -> LayerDocument:
    return LayerDocument.model_validate(record.document)


async def flatten_session(
    session: AsyncSession,
    record: EditSession,
    *,
    background: tuple[int, int, int, int] = WHITE,
    include_text: bool = True,
) -> bytes:
    """把当前文档拍平为 PNG，再交给像素工具。"""
    document = document_of(record)
    images: dict[uuid.UUID, bytes] = {}
    for layer in document.layers:
        if layer.asset_id is None:
            continue
        asset = await assets.get_for_user(session, record.user_id, layer.asset_id)
        if asset is None:
            continue
        images[asset.id] = await storage.get(asset.storage_key)
    return flatten(document, images, background=background, include_text=include_text)
