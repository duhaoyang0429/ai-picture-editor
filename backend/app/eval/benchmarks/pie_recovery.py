"""Paired recovery on PIE-Bench replacement/deletion. Model proposes once per case."""

import argparse
import asyncio
import copy
import gzip
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

from app.agent import reflection
from app.agent.graph import _build_messages
from app.agent.llm import _schema_of
from app.agent.plan import PlanError, validate
from app.edits.mask import apply_masked
from app.eval.benchmarks.common import OUTPUT, Client
from app.eval.benchmarks.pie_inputs import CLIP, DATA, HANDOFF
from app.layers import Layer, LayerDocument, LayerKind, LayerMissing
from app.services.agent import _inherit_selection
from app.tools import SPECS
from app.tools.context import TargetLayerMissing
from app.tools.region import _region, _target

CANVAS = "画布 512×512，唯一图像图层 id=base，名称=原图，可见，未锁定。当前选区已清除。"
DOC = LayerDocument(
    width=512,
    height=512,
    layers=[Layer(id="base", name="原图", kind=LayerKind.IMAGE, width=512, height=512)],
)
ARMS = ("normal", "free", "guard", "inherit", "both")
CHECKPOINT = DATA / "deepseek-flash-v1"


def read_cases():
    rows = json.loads((DATA / "mapping.json").read_text(encoding="utf8"))
    return {k: r for k, r in rows.items() if int(r["editing_type_id"]) in (1, 3)}


def failed_step(ident, row):
    tool = "erase_region" if int(row["editing_type_id"]) == 3 else "replace_region"
    return {
        "tool": tool,
        "params": {
            "prompt": row["editing_instruction"],
            "layer_id": "原图层",
            "mask_asset_id": ident,
        },
    }


async def collect(cases):
    CHECKPOINT.mkdir(exist_ok=True)
    client = Client(SimpleNamespace(provider="deepseek", model="deepseek-flash"))
    schemas = [_schema_of(s) for s in SPECS]
    gate = asyncio.Semaphore(8)

    async def one(i, r):
        path = CHECKPOINT / (i + ".json")
        if path.exists():
            return
        failed = failed_step(i, r)
        try:
            _target(DOC, failed["params"]["layer_id"], None)
        except TargetLayerMissing as exc:
            notice = reflection.revise_notice(r["editing_instruction"], failed, str(exc), [])
        else:
            raise AssertionError("Expected an actual target resolution failure")
        msgs = _build_messages(CANVAS, [], notice)
        wire = [
            dict(role="system" if m.type == "system" else "user", content=m.content) for m in msgs
        ]
        async with gate:
            response = await client.call(wire, schemas)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(dict(messages=wire, response=response), ensure_ascii=False), encoding="utf8"
        )
        tmp.replace(path)

    try:
        async with asyncio.TaskGroup() as tg:
            for i, r in cases.items():
                tg.create_task(one(i, r))
    finally:
        await client.http.aclose()


def mask_array(row):
    a = np.zeros(512 * 512, dtype=np.uint8)
    encoded = row["mask"]
    for s, n in zip(encoded[::2], encoded[1::2], strict=True):
        a[s : s + n] = 255
    a = a.reshape(512, 512)
    a[[0, -1], :] = 255
    a[:, [0, -1]] = 255
    return a


def to_png(im):
    out = io.BytesIO()
    im.save(out, format="PNG")
    return out.getvalue()


class Clip:
    def __init__(self):
        from tokenizers import Tokenizer

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.vision = ort.InferenceSession(
            str(DATA / "vision_model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.text = ort.InferenceSession(
            str(DATA / "text_model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = Tokenizer.from_file(str(DATA / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=77)

    def embed(self, model, input_name, value, output):
        inputs = {input_name: value}
        if "attention_mask" in {i.name for i in model.get_inputs()}:
            inputs["attention_mask"] = np.ones_like(value)
        vec = model.run([output], inputs)[0][0]
        return vec / np.linalg.norm(vec)

    def prompt(self, s):
        ids = self.tokenizer.encode(s.replace("[", "").replace("]", "")).ids
        return self.embed(self.text, "input_ids", np.asarray([ids], dtype=np.int64), "text_embeds")

    def image(self, im, mask):
        arr = np.array(im.convert("RGB"))
        arr[~mask] = 0
        resized = (
            np.asarray(
                Image.fromarray(arr).resize((224, 224), Image.Resampling.BICUBIC), dtype=np.float32
            )
            / 255
        )
        norm = (resized - [0.48145466, 0.4578275, 0.40821073]) / [
            0.26862954,
            0.26130258,
            0.27577711,
        ]
        return self.embed(
            self.vision,
            "pixel_values",
            norm.transpose(2, 0, 1)[None].astype("float32"),
            "image_embeds",
        )


def revised(response):
    try:
        calls = [
            dict(name=c["function"]["name"], args=json.loads(c["function"]["arguments"]))
            for c in response["message"].get("tool_calls") or []
        ]
        return validate(reflection.build_revised_steps(calls))
    except (ValueError, TypeError, PlanError):
        return []


async def outcome(arm, failed, steps):
    steps = copy.deepcopy(steps)
    if arm == "normal":
        return "executed", True
    if not steps:
        return "no_valid_plan", None
    if arm in ("guard", "both") and reflection.check_runtime_replan(failed, steps, [], DOC):
        return "guard_refusal", None
    if arm in ("inherit", "both"):
        steps = await _inherit_selection(None, None, failed, [failed], steps)
    if len(steps) != 1 or steps[0]["tool"] not in ("erase_region", "replace_region"):
        return "outside_replay_support", None
    if steps[0]["tool"] != failed["tool"]:
        return "different_operation", None
    params = steps[0]["params"]
    pinned = params.get("mask_asset_id")
    if pinned not in (None, failed["params"]["mask_asset_id"]):
        return "unknown_mask", None
    try:
        _target(DOC, params.get("layer_id"), None)
    except (TargetLayerMissing, LayerMissing):
        return "target_missing", None
    return "executed", bool(pinned)


async def evaluate(cases):
    clip = Clip()
    rows = []
    examples = {}
    stem = OUTPUT / "pie_recovery_v1"
    archive = stem.with_suffix(".jsonl.gz")
    saved = {}
    if archive.exists():
        with gzip.open(archive, "rt", encoding="utf8") as f:
            for line in f:
                row = json.loads(line)
                saved[row["id"]] = {k: row[k] for k in ("messages", "response")}
    with zipfile.ZipFile(DATA / "inputs.zip") as inputs:
        jpg = {Path(p).stem: p for p in inputs.namelist() if p.lower().endswith(".jpg")}
        for i, r in cases.items():
            assert jpg[i].endswith("/" + r["image_path"])
            original = inputs.read(jpg[i])
            candidate = (DATA / "edited" / (i + ".png")).read_bytes()
            source = Image.open(io.BytesIO(original)).convert("RGB")
            mask = mask_array(r)
            inside = mask > 0
            mask_png = to_png(Image.fromarray(mask))
            assert source.size == (512, 512) and inside.any() and not inside.all()
            artifact = saved.get(i) or json.loads(
                (CHECKPOINT / (i + ".json")).read_text(encoding="utf8")
            )
            failed = failed_step(i, r)
            plan = revised(artifact["response"])
            direction = clip.prompt(r["editing_prompt"]) - clip.prompt(r["original_prompt"])
            initial = clip.image(source, inside)
            metrics = {}
            arms = {}
            outputs = {}
            for arm in ARMS:
                status, pin = await outcome(arm, failed, plan)
                if pin not in metrics:
                    im = source
                    if pin is not None:
                        local = _region(
                            original, mask_png if pin else None, DOC.layers[0], source.size
                        )
                        im = Image.open(
                            io.BytesIO(apply_masked(original, candidate, local))
                        ).convert("RGB")
                    err = (np.asarray(im, dtype=float) - np.asarray(source, dtype=float))[~inside]
                    gain = (
                        0.0
                        if pin is None
                        else float(100 * np.dot(clip.image(im, inside) - initial, direction))
                    )
                    metrics[pin] = dict(
                        outside_mae=float(abs(err).mean()),
                        outside_mse=float((err**2).mean()),
                        clip_gain=gain,
                    )
                    outputs[pin] = im
                m = metrics[pin]
                arms[arm] = dict(
                    status=status,
                    uses_original_mask=pin,
                    **m,
                    joint=status == "executed" and m["outside_mae"] <= 1 and m["clip_gain"] > 0,
                )
            category = int(r["editing_type_id"])
            if category not in examples:
                examples[category] = (
                    i,
                    source,
                    Image.fromarray(mask).convert("RGB"),
                    outputs[arms["free"]["uses_original_mask"]],
                    outputs[arms["both"]["uses_original_mask"]],
                )
            rows.append(
                dict(
                    id=i,
                    category=r["editing_type_id"],
                    instruction=r["editing_instruction"],
                    source_sha256=hashlib.sha256(original).hexdigest(),
                    candidate_sha256=hashlib.sha256(candidate).hexdigest(),
                    plan=plan,
                    arms=arms,
                    **artifact,
                )
            )
    sheet = Image.new("RGB", (4 * 224, 2 * 255 + 24), "white")
    draw = ImageDraw.Draw(sheet)
    for k, name in enumerate(
        ("Source", "Initial selection", "Free recovery", "Guard + inheritance")
    ):
        draw.text((k * 224 + 5, 4), name, fill="black")
    for j, (category, (ident, *images)) in enumerate(sorted(examples.items())):
        top = 24 + 255 * j
        draw.text(
            (5, top), f"{'Replace' if category == 1 else 'Delete'} | PIE {ident}", fill="black"
        )
        for k, im in enumerate(images):
            sheet.paste(im.resize((224, 224), Image.Resampling.LANCZOS), (224 * k, top + 21))
    sheet.save(stem.with_suffix(".jpg"), quality=93)
    with gzip.open(stem.with_suffix(".jsonl.gz"), "wt", encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {}
    for a in ARMS:
        data = [r["arms"][a] for r in rows]
        summary[a] = dict(
            joint=sum(x["joint"] for x in data),
            status=dict(Counter(x["status"] for x in data)),
            **{
                k: float(np.mean([x[k] for x in data]))
                for k in ("outside_mae", "outside_mse", "clip_gain")
            },
        )
    diffs = np.array(
        [int(r["arms"]["both"]["joint"]) - int(r["arms"]["free"]["joint"]) for r in rows]
    )
    rng = np.random.default_rng(42)
    boot = rng.choice(diffs, size=(10000, len(rows))).mean(axis=1) * 100
    result = dict(
        n=len(rows),
        handoff=HANDOFF,
        clip=CLIP,
        summary=summary,
        wins=int(sum(diffs > 0)),
        losses=int(sum(diffs < 0)),
        ci95_pp=np.percentile(boot, [2.5, 97.5]).tolist(),
    )
    stem.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--collect", action="store_true", help="One paid DeepSeek repair per missing case"
    )
    args = parser.parse_args()
    cases = read_cases()
    assert len(cases) == 160
    asyncio.run(collect(cases) if args.collect else evaluate(cases))
