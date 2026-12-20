from __future__ import annotations

import io
import json
import re
import uuid
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from urllib.parse import quote

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app import storage
from app.models import AgentRun, Asset, EditSession
from app.models.asset import AssetKind
from app.ratios import ratio_of
from app.schemas.export import EXPORT_KINDS, ExportItemOut, ExportManifestOut
from app.services import sessions
from app.services.images import EXTENSIONS, probe

if TYPE_CHECKING:
    from app.agent.goal_state import DeliverableState, GoalState


class UnknownExportAsset(Exception):
    pass


class DeliverableNotFound(Exception):
    pass


class DeliverablesNotReady(Exception):
    pass


_DELIVERABLE_MIME = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}


@dataclass(frozen=True)
class DeliverableDownload:
    deliverable_id: str
    filename: str
    content_type: str
    data: bytes

    @property
    def disposition(self) -> str:
        return f"attachment; filename*=UTF-8''{quote(self.filename)}"


@dataclass(frozen=True)
class PackedExport:
    data: bytes
    filename: str
    manifest: ExportManifestOut | None = None

    @property
    def disposition(self) -> str:
        return f"attachment; filename*=UTF-8''{quote(self.filename)}"


def _safe_name(title: str) -> str:
    cleaned = re.sub(r"[^\w\u4e00-\u9fff\- ]+", "", title).strip()
    return (cleaned.replace(" ", "-") or "物料")[:40]


def _extension(asset: Asset | None) -> str:
    if asset is None:
        return "png"
    return EXTENSIONS.get(asset.image_format.upper(), "png")


def _pick(wall: list[Asset], asset_ids: list[uuid.UUID]) -> list[Asset]:
    by_id = {asset.id: asset for asset in wall}
    if asset_ids:
        chosen = []
        for asset_id in asset_ids:
            asset = by_id.get(asset_id)
            if asset is None:
                raise UnknownExportAsset
            chosen.append(asset)
        return chosen
    return [asset for asset in wall if asset.kind in EXPORT_KINDS]


async def _pixels(session: AsyncSession, record: EditSession, asset: Asset | None) -> bytes:
    # 惰性导入：app.tools 包会反向 import services.batch，而 batch 又依赖本模块。
    from app.tools.context import flatten_session

    if asset is None or asset.id == record.current_asset_id:
        return await flatten_session(session, record)
    return await storage.get(asset.storage_key)


async def pack(
    session: AsyncSession, record: EditSession, asset_ids: list[uuid.UUID]
) -> PackedExport:
    wall = await sessions.assets_of(session, record)
    chosen = _pick(wall, asset_ids)
    entries: list[tuple[Asset | None, bytes]] = []
    if chosen:
        for asset in chosen:
            entries.append((asset, await _pixels(session, record, asset)))
    else:
        from app.tools.context import flatten_session

        entries.append((None, await flatten_session(session, record)))

    created_at = datetime.now(UTC)
    items: list[ExportItemOut] = []
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        for index, (asset, data) in enumerate(entries, start=1):
            meta = probe(data)
            ratio = ratio_of(meta.width, meta.height)
            flattened = asset is None or asset.id == record.current_asset_id
            kind = "canvas" if flattened else asset.kind.value
            slug = (ratio.value if ratio else f"{meta.width}x{meta.height}").replace(":", "x")
            name = f"images/{index:02d}-{kind}-{slug}.{'png' if flattened else _extension(asset)}"
            zipped.writestr(name, data)
            items.append(
                ExportItemOut(
                    file=name,
                    kind=kind,
                    ratio=ratio.value if ratio else None,
                    width=meta.width,
                    height=meta.height,
                    asset_id=asset.id if asset else None,
                )
            )
        manifest = ExportManifestOut(
            title=record.title,
            session_id=record.id,
            created_at=created_at,
            items=items,
        )
        zipped.writestr(
            "manifest.json",
            json.dumps(manifest.model_dump(mode="json"), ensure_ascii=False, indent=2),
        )

    filename = f"{_safe_name(record.title)}-{created_at.strftime('%Y%m%d')}.zip"
    return PackedExport(data=archive.getvalue(), filename=filename, manifest=manifest)


def _deliverables_state(turn: AgentRun) -> GoalState:
    # 惰性导入：goal_state -> multimodal_planner -> reflection 会反向依赖 plan 的
    # 工具注册表，与 batch -> exports 形成导入环，独立启动 worker 时会崩溃。
    from app.agent.goal_state import load_goal_state

    state = load_goal_state(turn.goal_state)
    if state is None:
        raise DeliverablesNotReady("该轮次没有可下载的交付物")
    if state.phase not in {"completed", "needs_human_review"}:
        raise DeliverablesNotReady("该轮次尚未完成最终验收，暂无可下载交付物")
    return state


async def _fixed_deliverable(
    session: AsyncSession, user_id: uuid.UUID, deliv: DeliverableState
) -> tuple[Asset, bytes]:
    """已验收交付物永远按其 resolved_asset_id 的固定对象字节读取，绝不重新拍平当前画布。"""
    if deliv.status == "superseded":
        raise DeliverablesNotReady(f"交付物 {deliv.deliverable_id} 已失效")
    if not deliv.resolved_asset_id:
        raise DeliverablesNotReady(f"交付物 {deliv.deliverable_id} 尚无已验收的成品文件")
    try:
        asset_id = uuid.UUID(str(deliv.resolved_asset_id))
    except ValueError as exc:
        raise DeliverablesNotReady(f"交付物 {deliv.deliverable_id} 的成品文件无效") from exc
    asset = await session.scalar(
        select(Asset).where(Asset.id == asset_id, Asset.user_id == user_id)
    )
    if asset is None or asset.kind is AssetKind.MASK:
        raise DeliverablesNotReady(f"交付物 {deliv.deliverable_id} 的成品文件不可用")
    return asset, await storage.get(asset.storage_key)


def _deliverable_slug(deliv: DeliverableState, asset: Asset) -> str:
    ratio = ratio_of(asset.width, asset.height)
    raw = deliv.ratio or (ratio.value if ratio else None)
    return raw.replace(":", "x") if raw else f"{asset.width}x{asset.height}"


def _deliverable_name(index: int | None, deliv: DeliverableState, asset: Asset) -> str:
    prefix = f"{index:02d}-" if index is not None else ""
    return (
        f"{prefix}{deliv.deliverable_id}-{_deliverable_slug(deliv, asset)}.{_extension(asset)}"
    )


async def deliverable_download(
    session: AsyncSession,
    user_id: uuid.UUID,
    turn: AgentRun,
    deliverable_id: str,
) -> DeliverableDownload:
    state = _deliverables_state(turn)
    deliv = next(
        (d for d in state.deliverables if d.deliverable_id == deliverable_id),
        None,
    )
    if deliv is None:
        raise DeliverableNotFound(deliverable_id)
    asset, data = await _fixed_deliverable(session, user_id, deliv)
    return DeliverableDownload(
        deliverable_id=deliv.deliverable_id,
        filename=_deliverable_name(None, deliv, asset),
        content_type=_DELIVERABLE_MIME.get(asset.image_format.upper(), "application/octet-stream"),
        data=data,
    )


async def pack_deliverables(
    session: AsyncSession, record: EditSession, turn: AgentRun
) -> PackedExport:
    """打包某轮次已验收交付物：逐张读取 resolved_asset_id 的固定字节，与当前画布状态彻底解耦。"""
    state = _deliverables_state(turn)
    entries: list[tuple[DeliverableState, Asset, bytes]] = []
    for deliv in state.deliverables:
        if deliv.status == "superseded":
            continue
        try:
            asset, data = await _fixed_deliverable(session, record.user_id, deliv)
        except DeliverablesNotReady as exc:
            # 任一交付物缺失都必须整包失败，绝不能静默跳过并声称全部交付成功
            raise DeliverablesNotReady(
                f"交付物 {deliv.deliverable_id} 缺失或不完整，无法打包全部交付物：{exc}"
            ) from exc
        entries.append((deliv, asset, data))
    if not entries:
        raise DeliverablesNotReady("当前轮次没有可下载的已验收交付物")

    created_at = datetime.now(UTC)
    items: list[dict[str, object]] = []
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        for index, (deliv, asset, data) in enumerate(entries, start=1):
            name = f"deliverables/{_deliverable_name(index, deliv, asset)}"
            zipped.writestr(name, data)
            ratio = ratio_of(asset.width, asset.height)
            items.append(
                {
                    "file": name,
                    "deliverable_id": deliv.deliverable_id,
                    "description": deliv.description,
                    "artifact_ref": deliv.artifact_ref,
                    "ratio": deliv.ratio or (ratio.value if ratio else None),
                    "width": asset.width,
                    "height": asset.height,
                    "asset_id": str(asset.id),
                    "verified": bool(state.goal_achieved),
                }
            )
        manifest = {
            "title": record.title,
            "session_id": str(record.id),
            "turn_id": str(turn.id),
            "goal": turn.goal,
            "goal_achieved": bool(state.goal_achieved),
            "phase": state.phase,
            "created_at": created_at.isoformat(),
            "items": items,
        }
        zipped.writestr(
            "manifest.json",
            json.dumps(manifest, ensure_ascii=False, indent=2),
        )

    filename = f"{_safe_name(record.title)}-交付物-{created_at.strftime('%Y%m%d')}.zip"
    return PackedExport(data=archive.getvalue(), filename=filename)
