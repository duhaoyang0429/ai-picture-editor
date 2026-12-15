import argparse
import asyncio
import json
import os
import random
import re
import tempfile
import time
from pathlib import Path

import httpx

from app.config import ROOT_DIR, get_settings

CACHE = ROOT_DIR / ".data/benchmarks"
OUTPUT = ROOT_DIR / "evals/benchmarks"


def data(base, name):
    """base contains an immutable upstream commit. Never execute dataset code."""
    path = CACHE / base.split("/")[5] / name
    if not path.exists():
        response = httpx.get(base + "/" + name, follow_redirects=True, timeout=60)
        response.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            f.write(response.content)
        os.replace(f.name, path)
    raw = path.read_text(encoding="utf-8")
    if raw.lstrip().startswith("["):
        return json.loads(raw)
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def sample(groups, count, limit):
    rng = random.Random(42)
    strata = [rng.sample(rows, count) for rows in groups.values()]
    return [row for batch in zip(*strata, strict=True) for row in batch][:limit]


def parser():
    def positive(v):
        value = int(v)
        if value < 1:
            raise argparse.ArgumentTypeError("expected a positive integer")
        return value

    p = argparse.ArgumentParser()
    p.add_argument("--provider", choices=["deepseek", "dashscope"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--limit", type=positive, default=None)
    p.add_argument("--concurrency", type=positive, default=5)
    p.add_argument("--output-dir", type=Path, default=OUTPUT)
    return p


class Client:
    def __init__(self, args):
        s = get_settings()
        deep = args.provider == "deepseek"
        key = s.deepseek_api_key if deep else s.dashscope_api_key
        if not key:
            raise ValueError("Missing provider API key")
        url = "https://api.deepseek.com" if deep else s.dashscope_base_url + "/compatible-mode/v1"
        self.http = httpx.AsyncClient(
            base_url=url, headers={"Authorization": "Bearer " + key}, timeout=90
        )
        self.model = args.model
        self.options = {"thinking": {"type": "disabled"}} if deep else {"enable_thinking": False}

    async def call(self, messages, tools=None):
        body = dict(model=self.model, messages=messages, temperature=0, **self.options)
        if tools:
            body["tools"] = tools
        started = time.perf_counter()
        for attempt in range(4):
            try:
                r = await self.http.post("chat/completions", json=body)
                if r.status_code != 429 and r.status_code < 500:
                    break
                r.raise_for_status()
            except (httpx.TransportError, httpx.HTTPStatusError):
                if attempt == 3:
                    raise
                await asyncio.sleep(2**attempt)
        r.raise_for_status()
        reply = r.json()
        usage = reply["usage"]
        choice = reply["choices"][0]
        return dict(
            message=choice["message"],
            finish=choice["finish_reason"],
            model=reply["model"],
            request_id=reply["id"],
            ms=round((time.perf_counter() - started) * 1000, 2),
            prompt=usage["prompt_tokens"],
            completion=usage["completion_tokens"],
            cached=usage.get(
                "prompt_cache_hit_tokens",
                (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            ),
            attempts=attempt + 1,
        )


async def run(args, name, cases, evaluate, summarize, source):
    if args.concurrency < 1 or not cases:
        raise ValueError("Expected a positive case count and concurrency")
    client = Client(args)
    gate = asyncio.Semaphore(args.concurrency)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    slug = re.sub(r"[^a-zA-Z0-9_.-]", "_", args.model)
    stem = f"{name}_{args.provider}_{slug}_{len(cases)}"
    path = args.output_dir / (stem + ".json")
    rows = {}
    meta = dict(
        benchmark=name,
        provider=args.provider,
        model=args.model,
        upstream=source,
        seed=42,
        ids=[c["id"] for c in cases],
    )
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["meta"] != meta:
            raise ValueError("Checkpoint inputs differ")
        rows = saved["rows"]

    async def one(case):
        async with gate:
            if case["id"] not in rows:
                rows[case["id"]] = await evaluate(client, case)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(
                    json.dumps(dict(meta=meta, rows=rows), ensure_ascii=False), encoding="utf-8"
                )
                # Windows indexers can briefly hold the previous checkpoint open.
                for attempt in range(6):
                    try:
                        tmp.replace(path)
                        break
                    except PermissionError:
                        if attempt == 5:
                            raise
                        time.sleep(0.05 * 2**attempt)

    try:
        await asyncio.gather(*(one(c) for c in cases))
    finally:
        await client.http.aclose()
    summary = summarize(list(rows.values()))
    path.write_text(
        json.dumps(dict(meta=meta, rows=rows, summary=summary), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = ["| 指标 | 值 |", "|---|---:|"]
    lines.extend(f"| {key} | {value} |" for key, value in summary.items())
    path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(path)


def cost(traces):
    n = len(traces)
    responses = [r for trace in traces for r in trace]
    return dict(
        calls=sum(len(t) for t in traces) / n,
        ms=sum(r["ms"] for r in responses) / n,
        prompt=sum(r["prompt"] for r in responses) / n,
        completion=sum(r["completion"] for r in responses) / n,
        cached=(
            sum(r["cached"] for r in responses) / n
            if all(r["cached"] is not None for r in responses)
            else None
        ),
    )
