import uuid

from app.db import SessionFactory
from app.services import goal_agent, runs, tools


async def run_tool(_: dict, run_id: uuid.UUID) -> None:
    async with SessionFactory() as session:
        try:
            run = await runs.load(session, run_id)
        except runs.RunNotFound:
            return
        # 领取执行权、崩溃后回执核验与已落库终态的幂等补偿统一由 tools.execute 处理
        await tools.execute(session, run)


async def recover_goal_turn(_: dict, turn_id: uuid.UUID) -> bool:
    """显式或延时触发恢复租约过期、回调丢失或崩溃滞留的 Phase 2.2 目标驱动轮次。"""
    async with SessionFactory() as session:
        return await goal_agent.recover_goal_turn_state(session, turn_id)


async def scan_stale_goal_turns(_: dict) -> int:
    """ARQ 定时扫描任务：每 30 秒检查并恢复崩溃滞留的 Phase 2.2 目标驱动轮次。"""
    async with SessionFactory() as session:
        recovered = await goal_agent.scan_stale_goal_turns(session)
        return len(recovered)
