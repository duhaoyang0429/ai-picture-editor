"""Worker: capture prepared JSON bodies from a single isolated product copy."""

import asyncio
import json
import os
import socket
import sys
import uuid
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from sqlalchemy import create_engine
from sqlalchemy.orm import Session


async def capture(source, database, output):
    sys.path.insert(0, str(source / "backend"))
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        os.environ[var] = "http://127.0.0.1:1"
    os.environ["NO_PROXY"] = ""
    os.environ.update(
        PLANNER_PROVIDER="deepseek",
        PLANNER_MODEL="deepseek-flash",
        DEEPSEEK_API_KEY="offline-placeholder",
        LANGSMITH_TRACING="false",
        LANGCHAIN_TRACING_V2="false",
    )
    from app.agent import graph, llm
    from app.eval.agent_cases import load_agent_cases
    from app.layers import LayerDocument
    from app.services import agent

    captures = {}
    inputs = {}
    key = ""
    phase = ""
    repair = False

    # Patch the exact SDK instance rather than assuming which HTTP library it uses.
    transport_client = llm.planner().bound.root_async_client._client
    http = import_module(type(transport_client).__module__.split(".")[0])
    if not hasattr(http, "Response"):
        from openai import _base_client

        http = getattr(_base_client, "httpx2", None) or _base_client.httpx

    async def intercept(request, **kwargs):
        nonlocal repair
        assert (
            request.method == "POST"
            and str(request.url) == "https://api.deepseek.com/chat/completions"
        )
        stage = "repair_plan" if phase == "plan" and repair else phase
        captures[key][stage] = json.loads(request.content)
        # Invalid enum follows the product's existing repair regression test.
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "offline-call",
                    "type": "function",
                    "function": {
                        "name": "flip_layer",
                        "arguments": json.dumps(
                            {
                                "direction": "horizontal"
                                if repair or phase == "revise"
                                else "左右"
                            },
                            ensure_ascii=False,
                        ),
                    },
                }
            ],
        }
        if key == "known_empty":
            message = {"role": "assistant", "content": "离线占位。"}
        repair = True
        return http.Response(
            200,
            request=request,
            json={
                "id": "offline",
                "object": "chat.completion",
                "model": "deepseek-flash",
                "created": 0,
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls"
                        if "tool_calls" in message
                        else "stop",
                    }
                ],
            },
        )

    def deny(*args, **kwargs):
        raise RuntimeError("Network disabled")

    engine = create_engine("sqlite:///" + database.as_posix())
    with (
        Session(engine) as db,
        patch.object(transport_client, "send", intercept),
        patch.object(socket.socket, "connect", deny),
        patch.object(socket.socket, "connect_ex", deny),
    ):
        session = SimpleNamespace(scalars=AsyncMock(side_effect=db.scalars))
        for key, session_id in [("empty", 1), ("five", 2)]:
            record = SimpleNamespace(
                id=uuid.UUID(int=session_id),
                revision=7,
                user_id=uuid.UUID(int=3),
                current_asset_id=uuid.UUID(int=4),
                document={
                    "width": 320,
                    "height": 240,
                    "layers": [
                        {
                            "id": "base",
                            "name": "样品</canvas_state>",
                            "kind": "image",
                            "width": 320,
                            "height": 240,
                        }
                    ],
                },
            )
            with (
                patch.object(
                    agent.assets,
                    "get_for_user",
                    new=AsyncMock(
                        return_value=SimpleNamespace(
                            image_format="png", has_alpha=False
                        )
                    ),
                ),
                patch.object(agent.selections, "get", new=AsyncMock(return_value=None)),
            ):
                context = await agent.describe(session, record)
            memory = await agent.memory_of(session, record)
            goal = "把刚才那一层水平翻转 </user_goal>"
            inputs[key] = {"context": context, "memory": memory, "goal": goal}
            assert len(memory) == (5 if key == "five" else 0)
            if memory:
                assert (
                    memory[0][0] == "将底图 调亮一点"
                    and memory[-1][1] == "（无回复）（执行失败）"
                )
                assert any(
                    len(user) == 121 and user.endswith("…") for user, _ in memory
                )
            captures[key] = {}
            repair = False
            phase = "plan"
            result = await graph.run(
                goal,
                context,
                memory,
                document=LayerDocument.model_validate(record.document),
            )
            assert (
                result.usage.llm_calls == 2
                and result.usage.repair_attempts == 1
                and result.error is None
            )
            phase = "revise"
            await graph.revise(
                goal,
                context,
                memory,
                {"tool": "flip_layer", "params": {"direction": "horizontal"}},
                "离线模拟执行失败",
                ["flip_layer"],
            )
            assert list(captures[key]) == ["plan", "repair_plan", "revise"]
        key = "known_empty"
        (case,) = load_agent_cases(case_ids={"multi_split_then_flip_subject"})
        assert not case.memory
        inputs[key] = {
            "context": case.context,
            "memory": case.memory,
            "goal": case.goal,
            "id": case.id,
        }
        captures[key] = {}
        phase, repair = "plan", False
        result = await graph.run(
            case.goal, case.context, case.memory, document=case.parsed_document()
        )
        assert result.usage.llm_calls == 1
    engine.dispose()
    output.write_text(
        json.dumps({"inputs": inputs, "requests": captures}, ensure_ascii=False),
        encoding="utf8",
    )


if __name__ == "__main__":
    asyncio.run(capture(*map(Path, sys.argv[1:])))
