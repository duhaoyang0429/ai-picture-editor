import asyncio
import json
import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from app import events, storage
from app.edits.mask import overlay_png, rasterize_strokes, to_luma, union
from app.edits.segment import segment_points, warm_embedding
from app.models import EditSession
from app.models.asset import AssetKind, AssetSource
from app.services import assets
from app.tools.context import flatten_session

TTL = 24 * 3600


class StaleSelection(Exception):
    """画布已变，旧选区不能再用。"""


class EmptySelection(Exception):
    pass


def _key(session_id: uuid.UUID) -> str:
    return f"selection:{session_id}"


async def get(session_id: uuid.UUID, revision: int) -> dict | None:
    raw = await events.redis_client().get(_key(session_id))
    if not raw:
        return None
    payload = json.loads(raw)
    if payload.get("revision") != revision:
        return None
    return payload


async def clear(session_id: uuid.UUID) -> None:
    await events.redis_client().delete(_key(session_id))


async def clear_consumed(session_id: uuid.UUID, mask_id: str) -> None:
    """只清除本次使用的遮罩，不能删掉已在同一会话中重画的选区。"""
    await events.redis_client().eval(
        "local v=redis.call('get',KEYS[1]); "
        "if v and cjson.decode(v).mask_asset_id==ARGV[1] then "
        "return redis.call('del',KEYS[1]) end; return 0",
        1,
        _key(session_id),
        mask_id,
    )


async def save(session_id: uuid.UUID, payload: dict) -> None:
    await events.redis_client().set(_key(session_id), json.dumps(payload), ex=TTL)


async def prepare(session: AsyncSession, record: EditSession) -> None:
    source = await flatten_session(session, record)
    await asyncio.to_thread(warm_embedding, source)


async def select_points(
    session: AsyncSession,
    record: EditSession,
    revision: int,
    points: list[tuple[float, float]],
    *,
    append: bool,
) -> dict:
    _guard(record, revision)
    if not points:
        raise EmptySelection
    source = await flatten_session(session, record)
    current = await get(record.id, revision) if append else None
    markers = list((current or {}).get("markers") or [])
    if not append:
        markers = []
    for i, (x, y) in enumerate(points):
        markers.append({"index": len(markers) + 1 + i, "x": x, "y": y})
    coords = [(item["x"], item["y"]) for item in markers]
    overlay = await asyncio.to_thread(segment_points, source, coords)
    return await _store(session, record, revision, overlay, markers)


async def select_strokes(
    session: AsyncSession,
    record: EditSession,
    revision: int,
    strokes: list[list[tuple[float, float]]],
    radius: float,
) -> dict:
    _guard(record, revision)
    if not any(strokes):
        raise EmptySelection
    canvas = record.document
    size = (canvas["width"], canvas["height"])
    current = await get(record.id, revision)
    base = None
    markers = list((current or {}).get("markers") or [])
    if current:
        asset_id = uuid.UUID(current["mask_asset_id"])
        asset = await assets.get_for_user(session, record.user_id, asset_id)
        if asset is not None:
            base = to_luma(await storage.get(asset.storage_key), size)
    mask = rasterize_strokes(size, strokes, radius=radius, base=base)
    if base is not None:
        mask = union(base, mask)
    return await _store(session, record, revision, overlay_png(mask), markers)


async def _store(
    session: AsyncSession,
    record: EditSession,
    revision: int,
    overlay: bytes,
    markers: list[dict],
) -> dict:
    asset = await assets.create_from_bytes(
        session, record.user_id, overlay, AssetKind.MASK, AssetSource.TOOL
    )
    payload = {
        "revision": revision,
        "mask_asset_id": str(asset.id),
        "markers": markers,
    }
    # 上传期间画布可能已被提交。和写回共用同一把短锁，避免新选区落在旧版本上。
    from app.services import sessions

    live = await sessions.lock_canvas(session, record.id)
    _guard(live, revision)
    await save(record.id, payload)
    return payload


async def mask_bytes(
    session: AsyncSession, record: EditSession, mask_asset_id: str | None
) -> bytes:
    """显式 id 优先，让一轮计划的多个步骤共用同一张遮罩，不受修订号递增影响。"""
    stored = await get(record.id, record.revision)
    asset_id = mask_asset_id or (stored or {}).get("mask_asset_id")
    if not asset_id:
        raise EmptySelection
    try:
        parsed = uuid.UUID(asset_id)
    except ValueError as exc:
        if mask_asset_id:
            raise StaleSelection("选区失效，请重新选择") from exc
        raise EmptySelection from exc
    asset = await assets.get_for_user(session, record.user_id, parsed)
    if asset is None:
        if mask_asset_id:
            raise StaleSelection("选区失效，请重新选择")
        raise EmptySelection
    canvas = record.document
    # 画幅变了就别把旧遮罩拉伸上去，明确判为失效
    if (asset.width, asset.height) != (canvas["width"], canvas["height"]):
        raise StaleSelection
    return await storage.get(asset.storage_key)


def _guard(record: EditSession, revision: int) -> None:
    if revision != record.revision:
        raise StaleSelection
