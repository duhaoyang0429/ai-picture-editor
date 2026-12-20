"""正式产物引用（artifact_ref）解析与零信任运行期校验。

第一版仅支持：
- None / "canvas"：当前画布
- "original"（别名 "orig"）：当前会话初始原图
- "step:<step_id>" 或 "step:<step_id>:<index>"：同一 AgentRun 内已完成前序步骤的产物

不支持跨轮 "run:*" 或模型传入的任意 asset_id UUID，所有校验失败均 fail-closed 抛出
UserActionRequired，绝不静默回退到当前画布。
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app import storage
from app.models import AgentRun, EditSession, ToolRun
from app.models.asset import AssetKind
from app.models.tool_run import RunStatus
from app.services import assets
from app.tools.context import UserActionRequired, flatten_session

_STEP_REF_RE = re.compile(r"^step:(?P<step_id>[A-Za-z0-9_-]+)(?::(?P<index>\d+))?$")
_PRE_STEP_REF_RE = re.compile(r"^pre_step:(?P<step_id>[A-Za-z0-9_-]+)$")
_LEGACY_REPLAN_ID_RE = re.compile(r"^r\d+$")


@dataclass(frozen=True)
class ParsedArtifactRef:
    kind: str  # "canvas" | "original" | "step" | "pre_step"
    raw: str
    step_id: str | None = None
    index: int | None = None

    @property
    def canonical(self) -> str:
        if self.kind == "canvas":
            return "canvas"
        if self.kind == "original":
            return "original"
        assert self.step_id is not None
        if self.kind == "pre_step":
            return f"pre_step:{self.step_id}"
        if self.index is not None:
            return f"step:{self.step_id}:{self.index}"
        return f"step:{self.step_id}"


@dataclass(frozen=True)
class ResolvedArtifact:
    ref: str
    is_canvas: bool
    data: bytes
    asset_id: uuid.UUID | None = None
    source_tool: str | None = None
    source_run_id: uuid.UUID | None = None


def parse_artifact_ref(value: str | None) -> ParsedArtifactRef:
    """解析并校验第一版允许的 artifact_ref 语法。"""
    if value is None:
        return ParsedArtifactRef(kind="canvas", raw="canvas")
    cleaned = value.strip()
    if not cleaned or cleaned == "canvas":
        return ParsedArtifactRef(kind="canvas", raw="canvas")
    if cleaned in {"original", "orig"}:
        return ParsedArtifactRef(kind="original", raw="original")
    match = _STEP_REF_RE.match(cleaned)
    if match:
        step_id = match.group("step_id")
        raw_index = match.group("index")
        index = int(raw_index) if raw_index is not None else None
        return ParsedArtifactRef(kind="step", raw=cleaned, step_id=step_id, index=index)
    pre_match = _PRE_STEP_REF_RE.match(cleaned)
    if pre_match:
        return ParsedArtifactRef(
            kind="pre_step", raw=cleaned, step_id=pre_match.group("step_id"), index=None
        )
    raise ValueError(
        f"不支持的 artifact_ref：{value}"
        "（仅支持 canvas、original、step:<step_id>[:index] 或 pre_step:<step_id>）"
    )


def transitive_ancestors(steps: list[dict], step_id: str) -> set[str]:
    """计算指定步骤在活跃计划中的全部传递依赖祖先。"""
    by_id = {step["id"]: step for step in steps if not step.get("superseded")}
    ancestors: set[str] = set()
    stack = list((by_id.get(step_id) or {}).get("depends_on") or [])
    while stack:
        dep = stack.pop()
        if dep in ancestors or dep not in by_id:
            continue
        ancestors.add(dep)
        stack.extend(by_id[dep].get("depends_on") or [])
    return ancestors


async def resolve_source(
    session: AsyncSession,
    run: ToolRun,
    record: EditSession | None,
    *,
    artifact_ref: str | None,
    flatten_fn=flatten_session,
    assets_module=assets,
    storage_module=storage,
    require_tool: str | None = None,
    require_kind: AssetKind | None = None,
) -> ResolvedArtifact:
    """运行期零信任解析输入来源；任一归属、依赖或持久化核验失败即拒绝执行。"""
    try:
        parsed = parse_artifact_ref(artifact_ref)
    except ValueError as exc:
        raise UserActionRequired(str(exc)) from exc

    if parsed.kind == "canvas":
        if record is None:
            raise UserActionRequired("缺少会话上下文，无法读取当前画布。")
        return ResolvedArtifact(
            ref="canvas",
            is_canvas=True,
            data=await flatten_fn(session, record),
            asset_id=record.current_asset_id,
        )

    if parsed.kind == "original":
        if record is None:
            raise UserActionRequired("缺少会话上下文，无法读取会话原图。")
        asset = await assets_module.get_for_user(session, run.user_id, record.original_asset_id)
        if asset is None or asset.kind == AssetKind.MASK:
            raise UserActionRequired("无法读取会话原图，请重新核对素材。")
        data = await storage_module.get(asset.storage_key)
        return ResolvedArtifact(
            ref="original",
            is_canvas=False,
            data=data,
            asset_id=asset.id,
            source_tool="original",
        )

    if parsed.kind == "pre_step":
        return await _resolve_pre_step_artifact(
            session,
            run,
            record,
            parsed,
            assets_module=assets_module,
            storage_module=storage_module,
            require_kind=require_kind,
        )

    return await _resolve_step_artifact(
        session,
        run,
        parsed,
        assets_module=assets_module,
        storage_module=storage_module,
        require_tool=require_tool,
        require_kind=require_kind,
    )


async def _resolve_step_artifact(
    session: AsyncSession,
    run: ToolRun,
    parsed: ParsedArtifactRef,
    *,
    assets_module,
    storage_module,
    require_tool: str | None,
    require_kind: AssetKind | None,
) -> ResolvedArtifact:
    from app.services import tools as tool_service

    plan = await session.scalar(
        select(AgentRun.plan).where(
            AgentRun.user_id == run.user_id,
            AgentRun.session_id == run.session_id,
            AgentRun.plan.contains([{"run_id": str(run.id)}]),
        )
    )
    active = [step for step in (plan or []) if not step.get("superseded")]
    current_idx = next(
        (i for i, step in enumerate(active) if step.get("run_id") == str(run.id)),
        -1,
    )
    if current_idx < 0:
        raise UserActionRequired("没有可核实的当前计划上下文，无法引用前序步骤产物。")

    current_step = active[current_idx]
    target_step_id = parsed.step_id
    assert target_step_id is not None

    # 兼容数字简写 step:1 -> s1
    by_id = {step["id"]: idx for idx, step in enumerate(active)}
    if target_step_id not in by_id and target_step_id.isdigit() and f"s{target_step_id}" in by_id:
        target_step_id = f"s{target_step_id}"

    target_idx = by_id.get(target_step_id)
    if target_idx is None or target_idx >= current_idx:
        raise UserActionRequired(f"找不到已完成的前序步骤 {parsed.step_id}，已停止执行。")

    target_step = active[target_idx]
    ancestors = transitive_ancestors(active, current_step["id"])
    # 常规计划及多批次修订（r2_1、r3_1 等）必须存在显式/传递 depends_on 依赖；
    # 仅向后兼容旧单次重规划（r1、r2）引用重规划前已成功的前序步骤。
    is_legacy_post_replan_ref = (
        bool(_LEGACY_REPLAN_ID_RE.match(str(current_step["id"])))
        and not str(target_step["id"]).startswith("r")
        and target_step.get("status") == "succeeded"
    )
    if target_step["id"] not in ancestors and not is_legacy_post_replan_ref:
        raise UserActionRequired(f"步骤 {target_step['id']} 不是当前步骤的依赖前驱，已停止执行。")

    if target_step.get("status") != "succeeded" or not target_step.get("run_id"):
        raise UserActionRequired(f"前序步骤 {target_step['id']} 尚未完成，已停止执行。")
    if require_tool and target_step.get("tool") != require_tool:
        raise UserActionRequired("前序步骤不是预期的来源工具，已停止执行。")

    previous = await session.get(ToolRun, uuid.UUID(target_step["run_id"]))
    if (
        previous is None
        or previous.user_id != run.user_id
        or previous.session_id != run.session_id
        or previous.status is not RunStatus.SUCCEEDED
        or previous.tool != target_step["tool"]
    ):
        raise UserActionRequired("无法核实前序步骤执行记录，已停止执行。")
    if require_tool and previous.tool != require_tool:
        raise UserActionRequired("无法核实前序步骤来源工具，已停止执行。")
    if require_tool == "generate_marketing" and previous.params.get("count") != 1:
        raise UserActionRequired("上一步营销图包含多张候选，请先选图再出尺寸。")

    verified, payload = await tool_service.verified_result(session, previous)
    if not verified:
        raise UserActionRequired("前序步骤尚未形成可核验的持久化写入回执，已停止执行。")

    ids = payload.get("asset_ids")
    if not isinstance(ids, list) or not ids:
        raise UserActionRequired(f"前序步骤 {target_step['id']} 没有可引用的图片产物。")

    if parsed.index is None:
        if len(ids) != 1:
            raise UserActionRequired(
                f"前序步骤 {target_step['id']} 产出了 {len(ids)} 张候选，请先选图或指定索引。"
            )
        chosen_id_raw = ids[0]
        canonical = f"step:{target_step['id']}"
    else:
        if parsed.index < 0 or parsed.index >= len(ids):
            raise UserActionRequired(
                f"前序步骤 {target_step['id']} 索引 {parsed.index} 越界（共 {len(ids)} 张）。"
            )
        chosen_id_raw = ids[parsed.index]
        canonical = f"step:{target_step['id']}:{parsed.index}"

    asset = await assets_module.get_for_user(session, run.user_id, uuid.UUID(chosen_id_raw))
    if asset is None or asset.kind == AssetKind.MASK:
        raise UserActionRequired("前序步骤产出的素材不可用，请重新核对。")
    if require_kind is not None and asset.kind != require_kind:
        raise UserActionRequired("前序步骤产出的素材类型不符，请重新核对。")

    data = await storage_module.get(asset.storage_key)
    return ResolvedArtifact(
        ref=canonical,
        is_canvas=False,
        data=data,
        asset_id=asset.id,
        source_tool=previous.tool,
        source_run_id=previous.id,
    )


async def _resolve_pre_step_artifact(
    session: AsyncSession,
    run: ToolRun,
    record: EditSession | None,
    parsed: ParsedArtifactRef,
    *,
    assets_module,
    storage_module,
    require_kind: AssetKind | None,
) -> ResolvedArtifact:
    """零信任解析某前序步骤执行前的干净图层/画布快照，用于修复已写回画布的损坏步骤。"""
    plan = await session.scalar(
        select(AgentRun.plan).where(
            AgentRun.user_id == run.user_id,
            AgentRun.session_id == run.session_id,
            AgentRun.plan.contains([{"run_id": str(run.id)}]),
        )
    )
    active = [step for step in (plan or []) if not step.get("superseded")]
    current_idx = next(
        (i for i, step in enumerate(active) if step.get("run_id") == str(run.id)),
        -1,
    )
    if current_idx < 0:
        raise UserActionRequired("没有可核实的当前计划上下文，无法读取步骤执行前快照。")

    current_step = active[current_idx]
    target_step_id = parsed.step_id
    assert target_step_id is not None

    by_id = {step["id"]: idx for idx, step in enumerate(active)}
    if target_step_id not in by_id and target_step_id.isdigit() and f"s{target_step_id}" in by_id:
        target_step_id = f"s{target_step_id}"

    target_idx = by_id.get(target_step_id)
    if target_idx is None or target_idx >= current_idx:
        raise UserActionRequired(f"找不到已完成的前序步骤 {parsed.step_id}，无法读取执行前快照。")

    target_step = active[target_idx]
    ancestors = transitive_ancestors(active, current_step["id"])
    if target_step["id"] not in ancestors:
        raise UserActionRequired(
            f"步骤 {target_step['id']} 不是当前步骤的依赖前驱，禁止读取其执行前快照。"
        )
    if target_step.get("status") != "succeeded":
        raise UserActionRequired(f"前序步骤 {target_step['id']} 尚未完成，无法读取执行前快照。")

    # 优先取该步骤执行前服务端记录的目标图层快照，其次画布当前图快照
    raw_asset_id: str | None = None
    pre_target_layer = target_step.get("pre_target_layer_id")
    pre_layer_assets = target_step.get("pre_layer_asset_ids") or {}
    if pre_target_layer and isinstance(pre_layer_assets, dict):
        raw_asset_id = pre_layer_assets.get(str(pre_target_layer))
    if not raw_asset_id:
        raw_asset_id = target_step.get("pre_canvas_asset_id")
    if not raw_asset_id and record is not None and target_step.get("pre_canvas_revision") == 1:
        raw_asset_id = str(record.original_asset_id) if record.original_asset_id else None

    if not raw_asset_id:
        raise UserActionRequired(
            f"前序步骤 {target_step['id']} 缺少可核实的执行前快照，请核对画布后重试。"
        )

    asset = await assets_module.get_for_user(session, run.user_id, uuid.UUID(str(raw_asset_id)))
    if asset is None or asset.kind == AssetKind.MASK:
        raise UserActionRequired("执行前快照素材不可用，请重新核对。")
    if require_kind is not None and asset.kind != require_kind:
        raise UserActionRequired("执行前快照素材类型不符，请重新核对。")

    data = await storage_module.get(asset.storage_key)
    return ResolvedArtifact(
        ref=f"pre_step:{target_step['id']}",
        is_canvas=False,
        data=data,
        asset_id=asset.id,
        source_tool="pre_step_snapshot",
    )
