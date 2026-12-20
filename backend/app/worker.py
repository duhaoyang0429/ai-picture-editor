from arq.connections import RedisSettings
from arq.cron import cron

from app.config import get_settings
from app.tasks import TASKS, scan_stale_goal_turns

settings = get_settings()


class WorkerSettings:
    """ARQ worker 入口。新增异步任务需在 app.tasks.TASKS 中注册。"""

    redis_settings = RedisSettings.from_dsn(settings.redis_url)
    functions = TASKS
    cron_jobs = [cron(scan_stale_goal_turns, second={0, 30})]
    max_jobs = 4
    job_timeout = 300
    keep_result = 3600
