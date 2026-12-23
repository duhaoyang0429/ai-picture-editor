import asyncio
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app import events
from app.models.tool_run import RunStatus, ToolRun

_ACTIVE_RUNS: set[uuid.UUID] = set()
_RELEASE_LEASE_LUA = (
    "if redis.call('get', KEYS[1]) == ARGV[1] then "
    "return redis.call('del', KEYS[1]) else return 0 end"
)


class RunNotFound(Exception):
    pass


def _lease_key(run_id: uuid.UUID) -> str:
    return f"run:lease:{run_id}"


@asynccontextmanager
async def lease(run_id: uuid.UUID, ttl_seconds: int = 300) -> AsyncIterator[bool]:
    """轻量执行租约：区分在途并发投递与崩溃后重投，不跨慢调用持有数据库锁。"""
    if run_id in _ACTIVE_RUNS:
        yield False
        return
    _ACTIVE_RUNS.add(run_id)
    token = uuid.uuid4().hex
    key = _lease_key(run_id)
    acquired_redis = False
    try:
        acquired_redis = bool(await events.redis_client().set(key, token, nx=True, ex=ttl_seconds))
        if not acquired_redis:
            yield False
            return
        yield True
    finally:
        try:
            if acquired_redis:
                await asyncio.shield(events.redis_client().eval(_RELEASE_LEASE_LUA, 1, key, token))
        except Exception:
            pass
        finally:
            _ACTIVE_RUNS.discard(run_id)


def snapshot(run: ToolRun) -> dict:
    return {
        "id": str(run.id),
        "tool": run.tool,
        "status": run.status,
        "progress": run.progress,
        "stage": run.stage,
        "error": run.error,
        "result": run.result or {},
    }


async def create(
    session: AsyncSession,
    user_id: uuid.UUID,
    tool: str,
    params: dict,
    session_id: uuid.UUID | None = None,
    *,
    commit: bool = True,
    canvas_guard: dict | None = None,
) -> ToolRun:
    run = ToolRun(
        user_id=user_id,
        session_id=session_id,
        tool=tool,
        params=params,
        stage="等待开始",
        canvas_guard=canvas_guard,
    )
    session.add(run)
    if commit:
        await session.commit()
        await session.refresh(run)
    else:
        await session.flush()
    return run


async def get(session: AsyncSession, run_id: uuid.UUID, user_id: uuid.UUID) -> ToolRun:
    run = await session.scalar(
        select(ToolRun).where(ToolRun.id == run_id, ToolRun.user_id == user_id)
    )
    if run is None:
        raise RunNotFound
    return run


async def load(session: AsyncSession, run_id: uuid.UUID) -> ToolRun:
    run = await session.get(ToolRun, run_id)
    if run is None:
        raise RunNotFound
    return run


async def lock(session: AsyncSession, run_id: uuid.UUID) -> ToolRun:
    run = await session.scalar(
        select(ToolRun)
        .where(ToolRun.id == run_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    if run is None:
        raise RunNotFound
    return run


async def _commit(session: AsyncSession, run: ToolRun) -> None:
    await session.commit()
    await events.publish(run.id, snapshot(run))


async def start(session: AsyncSession, run: ToolRun) -> None:
    run.status = RunStatus.RUNNING
    run.started_at = datetime.now(UTC)
    run.progress = 5
    run.stage = "已开始"
    await _commit(session, run)


async def report(
    session: AsyncSession,
    run: ToolRun,
    progress: int,
    stage: str,
    result: dict | None = None,
) -> None:
    run.progress = max(run.progress, progress)
    run.stage = stage
    if result is not None:
        run.result = result
    await _commit(session, run)


async def finish(
    session: AsyncSession,
    run: ToolRun,
    *,
    status: RunStatus,
    result: dict | None = None,
    error: str | None = None,
    failure_kind: str | None = None,
    commit: bool = True,
) -> None:
    run.status = status
    run.result = result or {}
    run.error = error
    run.failure_kind = (
        str(failure_kind) if status is RunStatus.FAILED and failure_kind is not None else None
    )
    run.progress = 100 if status is RunStatus.SUCCEEDED else run.progress
    run.stage = "已完成" if status is RunStatus.SUCCEEDED else "已结束"
    run.finished_at = datetime.now(UTC)
    if commit:
        await _commit(session, run)
