from app.tasks.ping import ping
from app.tasks.tools import recover_goal_turn, run_tool

TASKS = [ping, run_tool, recover_goal_turn]

__all__ = ["TASKS", "ping", "recover_goal_turn", "run_tool"]
