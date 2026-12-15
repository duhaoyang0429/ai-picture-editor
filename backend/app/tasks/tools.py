import uuid

from app.db import SessionFactory
from app.services import runs, tools


async def run_tool(_: dict, run_id: uuid.UUID) -> None:
    async with SessionFactory() as session:
        try:
            run = await runs.load(session, run_id)
        except runs.RunNotFound:
            return
        # 领取执行权、崩溃后回执核验与已落库终态的幂等补偿统一由 tools.execute 处理
        await tools.execute(session, run)
