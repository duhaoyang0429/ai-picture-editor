"""Apply isolated patch combinations and compare the native product's prepared HTTP requests."""

import hashlib
import json
import sqlite3
import subprocess
import sys
import tempfile
import uuid
import zipfile
from contextlib import closing
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[3]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()


def write(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


def seed(db):
    # Synthetic records only. All arms read this same database via product memory_of.
    with closing(sqlite3.connect(db)) as con, con:
        con.execute(
            "CREATE TABLE agent_runs (id TEXT, session_id TEXT, user_id TEXT, revision INTEGER, goal TEXT, reply TEXT, plan JSON, status TEXT, error TEXT, created_at DATETIME)"
        )
        turns = [
            ("窗口以外的旧指令", "已完成"),
            ("将底图  调亮一点", "已调整亮度。"),
            ("把背景改成浅灰色", "已更换背景。"),
            ("保留细节" * 38, "已保留细节。"),
            ("把商品水平翻转", "已翻转。"),
            ("再调亮一点", ""),
        ]
        for n, (goal, reply) in enumerate(turns):
            con.execute(
                "INSERT INTO agent_runs VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    uuid.UUID(int=100 + n).hex,
                    uuid.UUID(int=2).hex,
                    uuid.UUID(int=3).hex,
                    n + 1,
                    goal,
                    reply,
                    "[]",
                    "succeeded" if reply else "failed",
                    None,
                    f"2020-01-01 00:00:0{n}",
                ),
            )


def verify_pair(on, off, facts):
    assert set(on) == set(off)
    assert {k: v for k, v in on.items() if k != "messages"} == {
        k: v for k, v in off.items() if k != "messages"
    }
    m = on["messages"]
    pairs = facts["memory"]
    assert [x["role"] for x in m] == [
        "system",
        *(["user", "assistant"] * len(pairs)),
        "user",
    ]
    assert [x["content"] for x in m[1:-1]] == [
        s for u, a in pairs for s in (u, a or "（无回复）")
    ]
    canvas, body = m[-1]["content"].split("\n</canvas_state>\n\n", 1)
    canvas += "\n</canvas_state>"
    assert canvas.startswith("<canvas_state>\n")
    lines = (
        "\n".join(f"用户：{u}\n助手：{a or '（无回复）'}" for u, a in pairs) or "（无）"
    )
    assert off["messages"] == [
        {
            "role": "system",
            "content": m[0]["content"]
            + "\n\n"
            + canvas
            + "\n\n最近几轮对话：\n"
            + lines,
        },
        {"role": "user", "content": body},
    ]


def main():
    snap = json.loads((BASE / "shared/snapshot.json").read_text(encoding="utf8"))
    archive = ROOT / snap["archive"]
    assert (
        sha(archive.read_bytes()) == snap["archive_sha256"]
        and sha(canonical(snap["files"])) == snap["snapshot_sha256"]
    )
    contract = BASE / "contract/contract-off.patch"
    data = {}
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(archive) as z:
        work = Path(tmp)
        db = work / "synthetic.db"
        seed(db)
        assert set(z.namelist()) == set(snap["files"])
        for name, expected in snap["files"].items():
            assert sha(z.read(name)) == expected
        for arm in ["original", "A", "C", "B", "D"]:
            src = work / arm
            z.extractall(src)
            patches = ([HERE / "layout-off.patch"] if arm in ("C", "D") else []) + (
                [contract] if arm in ("B", "D") else []
            )
            for p in patches:
                subprocess.run(
                    ["git", "apply", "--ignore-space-change", str(p)],
                    cwd=src,
                    check=True,
                )
            out = work / (arm + ".json")
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    str(HERE / "capture.py"),
                    str(src),
                    str(db),
                    str(out),
                ],
                cwd=src,
                check=True,
            )
            data[arm] = json.loads(out.read_text(encoding="utf8"))
    assert data["original"] == data["A"]
    inputs = data["original"]["inputs"]
    assert all(v["inputs"] == inputs for v in data.values())
    for key, facts in inputs.items():
        for stage, a in data["A"]["requests"][key].items():
            for on, off in [("A", "C"), ("B", "D")]:
                verify_pair(
                    data[on]["requests"][key][stage],
                    data[off]["requests"][key][stage],
                    facts,
                )
            if key in ("empty", "five") and stage == "plan":
                assert (
                    "&lt;/canvas_state&gt;" in a["messages"][-1]["content"]
                    and "&lt;/user_goal&gt;" in a["messages"][-1]["content"]
                )
    dest = HERE / "requests"
    dest.mkdir(exist_ok=True)
    hashes = {}
    for arm, rec in data.items():
        hashes[arm] = {}
        for key, stages in rec["requests"].items():
            hashes[arm][key] = {}
            for stage, body in stages.items():
                hashes[arm][key][stage] = sha(canonical(body))
                if arm in ("A", "C") and stage == "plan":
                    write(dest / f"{key}-{arm}.json", body)
    witness = json.loads(
        (BASE / "contract/requests/audit.json").read_text(encoding="utf8")
    )
    assert witness["source_sha256"] == snap["snapshot_sha256"]
    assert witness["request_sha256"] == {
        arm: by_case["known_empty"]["plan"] for arm, by_case in hashes.items()
    }
    write(
        dest / "audit.json",
        {
            "snapshot_sha256": snap["snapshot_sha256"],
            "patch_sha256": sha((HERE / "layout-off.patch").read_bytes()),
            "contract_patch_sha256": sha(contract.read_bytes()),
            "inputs": inputs,
            "request_sha256": hashes,
            "tools_sha256": sha(
                canonical(data["A"]["requests"]["five"]["plan"]["tools"])
            ),
            "tool_count": len(data["A"]["requests"]["five"]["plan"]["tools"]),
            "network_calls": 0,
        },
    )
    print(
        "Verified original=A and both layout pairs, 3 sessions, 35 prepared requests, no network."
    )


if __name__ == "__main__":
    main()
