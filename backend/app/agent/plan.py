import enum
from dataclasses import dataclass, field

from app.layers import AmbiguousLayer, LayerDocument, LayerKind, LayerMissing, resolve_unique_layer
from app.services import tools as tool_service
from app.tools import UnknownTool, spec_of
from app.tools.artifacts import parse_artifact_ref, transitive_ancestors

MAX_STEPS = 8

PENDING = "pending"
WAITING = "waiting"
QUEUED = "queued"
RUNNING = "running"
SUCCEEDED = "succeeded"
FAILED = "failed"
CANCELED = "canceled"

_OPEN = {PENDING, WAITING, QUEUED, RUNNING}
_BLOCKED = {FAILED, CANCELED}

LAYER_CREATORS = frozenset({"split_layers", "promote_object_to_layer"})
_IMAGE_ONLY_TOOLS = frozenset(
    {"replace_region", "erase_region", "remove_background", "adjust_image"}
)
_TEXT_ONLY_TOOLS = frozenset({"set_layer_text"})
_ARTIFACT_PRODUCERS = frozenset(
    {
        "generate_image",
        "generate_marketing",
        "prepare_delivery_sizes",
        "replace_background",
        "expand_canvas",
        "upscale_image",
        "remove_background",
        "adjust_image",
        "erase_region",
        "replace_region",
        "split_layers",
        "promote_object_to_layer",
    }
)


class IssueKind(enum.StrEnum):
    INVALID_PARAMS = "invalid_params"
    UNKNOWN_TOOL = "unknown_tool"
    TARGET_MISSING = "target_missing"
    AMBIGUOUS_LAYER = "ambiguous_layer"
    AMBIGUOUS_SOURCE = "ambiguous_source"
    WRONG_LAYER_KIND = "wrong_layer_kind"
    STRUCTURE = "structure"


@dataclass(frozen=True)
class PlanIssue:
    kind: IssueKind
    message: str
    step_index: int | None = None
    tool: str | None = None
    params: dict = field(default_factory=dict)
    invalid_fields: tuple[str, ...] = ()

    @property
    def repairable(self) -> bool:
        return self.kind in {
            IssueKind.INVALID_PARAMS,
            IssueKind.TARGET_MISSING,
            IssueKind.WRONG_LAYER_KIND,
        }

    @property
    def needs_clarification(self) -> bool:
        return self.kind in {IssueKind.AMBIGUOUS_LAYER, IssueKind.AMBIGUOUS_SOURCE}


class PlanError(Exception):
    pass


class PlanValidationError(PlanError):
    def __init__(self, issue: PlanIssue) -> None:
        super().__init__(issue.message)
        self.issue = issue


def assemble(raw: list[dict]) -> list[dict]:
    """补全步骤 id、顺序依赖与初始状态，并拒绝超长或成环的计划。"""
    if len(raw) > MAX_STEPS:
        raise PlanError(f"计划超过 {MAX_STEPS} 步，请拆成多次说明")

    steps: list[dict] = []
    for index, item in enumerate(raw, start=1):
        step_id = item.get("id") or f"s{index}"
        depends = item.get("depends_on")
        if depends is None:
            depends = [steps[-1]["id"]] if steps else []
        steps.append(
            {
                "id": step_id,
                "tool": item["tool"],
                "params": item.get("params") or {},
                "depends_on": list(depends),
                "run_id": item.get("run_id"),
                "status": item.get("status") or PENDING,
            }
        )

    known = {step["id"] for step in steps}
    for step in steps:
        missing = [dep for dep in step["depends_on"] if dep not in known]
        if missing:
            raise PlanError(f"步骤 {step['id']} 依赖了不存在的步骤")
    if _cyclic(steps):
        raise PlanError("计划步骤存在循环依赖")
    return steps


def _validate_layer(
    tool_name: str,
    params: dict,
    document: LayerDocument,
    goal: str,
    step_index: int,
) -> dict:
    raw_layer_id = params.get("layer_id")
    if not raw_layer_id:
        return params
    try:
        layer = resolve_unique_layer(document, raw_layer_id, goal=goal)
    except AmbiguousLayer as exc:
        raise PlanValidationError(
            PlanIssue(
                kind=IssueKind.AMBIGUOUS_LAYER,
                message=str(exc),
                step_index=step_index,
                tool=tool_name,
                params=params,
                invalid_fields=("layer_id",),
            )
        ) from exc
    except LayerMissing as exc:
        raise PlanValidationError(
            PlanIssue(
                kind=IssueKind.TARGET_MISSING,
                message=str(exc),
                step_index=step_index,
                tool=tool_name,
                params=params,
                invalid_fields=("layer_id",),
            )
        ) from exc

    if tool_name in _IMAGE_ONLY_TOOLS and layer.kind is not LayerKind.IMAGE:
        raise PlanValidationError(
            PlanIssue(
                kind=IssueKind.WRONG_LAYER_KIND,
                message=f"图层「{layer.name}」不是图像图层，无法执行该操作",
                step_index=step_index,
                tool=tool_name,
                params=params,
                invalid_fields=("layer_id",),
            )
        )
    if tool_name in _TEXT_ONLY_TOOLS and layer.kind is not LayerKind.TEXT:
        raise PlanValidationError(
            PlanIssue(
                kind=IssueKind.WRONG_LAYER_KIND,
                message=f"图层「{layer.name}」不是文字图层，无法修改文字",
                step_index=step_index,
                tool=tool_name,
                params=params,
                invalid_fields=("layer_id",),
            )
        )

    # 确定性纠偏：唯一匹配的别名/后缀直接规范化为真实 ID，不再浪费一次模型调用
    if layer.id != raw_layer_id:
        return {**params, "layer_id": layer.id}
    return params


def validate(
    raw: list[dict],
    *,
    document: LayerDocument | None = None,
    goal: str = "",
) -> list[dict]:
    checked: list[dict] = []
    dynamic_layers = False
    for index, step in enumerate(raw):
        tool_name = step["tool"]
        raw_params = dict(step.get("params") or {})
        try:
            spec = spec_of(tool_name)
        except UnknownTool as exc:
            raise PlanValidationError(
                PlanIssue(
                    kind=IssueKind.UNKNOWN_TOOL,
                    message=str(exc),
                    step_index=index,
                    tool=tool_name,
                    params=raw_params,
                )
            ) from exc

        try:
            params = tool_service.validate(spec.name, raw_params)
        except tool_service.InvalidParams as exc:
            raise PlanValidationError(
                PlanIssue(
                    kind=IssueKind.INVALID_PARAMS,
                    message=str(exc),
                    step_index=index,
                    tool=spec.name,
                    params=raw_params,
                    invalid_fields=exc.fields,
                )
            ) from exc

        if document is not None and not dynamic_layers:
            params = _validate_layer(spec.name, params, document, goal, index)

        if spec.name in LAYER_CREATORS:
            dynamic_layers = True

        checked.append({**step, "tool": spec.name, "params": params})

    try:
        steps = assemble(checked)
    except PlanError as exc:
        raise PlanValidationError(PlanIssue(kind=IssueKind.STRUCTURE, message=str(exc))) from exc
    _validate_sources(steps, raw)
    return steps


def _expected_artifact_count(step: dict) -> int:
    tool = step["tool"]
    params = step.get("params") or {}
    if tool in {"generate_marketing", "replace_background", "generate_image"}:
        return int(params.get("count") or 1)
    if tool == "prepare_delivery_sizes":
        ratios = params.get("ratios") or []
        return len(dict.fromkeys(ratios)) if ratios else 1
    if tool in {"split_layers", "promote_object_to_layer"}:
        return 2
    return 1


def _validate_sources(steps: list[dict], raw: list[dict]) -> None:
    by_id = {step["id"]: step for step in steps}
    for i, step in enumerate(steps):
        raw_params = raw[i].get("params") or {}
        if step["tool"] == "prepare_delivery_sizes":
            previous = steps[i - 1] if i else None
            has_marketing = previous is not None and previous["tool"] == "generate_marketing"
            has_explicit_source = "source" in raw_params and raw_params.get("source") is not None
            has_explicit_ref = (
                "artifact_ref" in raw_params and raw_params.get("artifact_ref") is not None
            )
            # 在确认前固化来源。单独出尺寸以及明确指定画布或 artifact_ref 的请求保持原行为。
            if has_marketing and not has_explicit_source and not has_explicit_ref:
                step["params"]["source"] = "previous_marketing"
            if step["params"].get("source") == "previous_marketing":
                if not has_marketing or previous["id"] not in step["depends_on"]:
                    raise PlanValidationError(
                        PlanIssue(
                            kind=IssueKind.STRUCTURE,
                            message="出尺寸需要先生成一张营销图，或明确选择当前画布。",
                        )
                    )
                if previous["params"]["count"] != 1:
                    raise PlanValidationError(
                        PlanIssue(
                            kind=IssueKind.AMBIGUOUS_SOURCE,
                            message="要先生成多张候选供你挑选，还是只生成一张并直接适配尺寸？",
                        )
                    )
                if not step["params"].get("artifact_ref"):
                    step["params"]["artifact_ref"] = f"step:{previous['id']}"

        artifact_ref = step["params"].get("artifact_ref")
        if not artifact_ref:
            continue
        parsed = parse_artifact_ref(artifact_ref)
        if parsed.kind != "step":
            continue
        assert parsed.step_id is not None
        target_id = parsed.step_id
        if target_id not in by_id and target_id.isdigit() and f"s{target_id}" in by_id:
            target_id = f"s{target_id}"
            step["params"]["artifact_ref"] = (
                f"step:{target_id}:{parsed.index}"
                if parsed.index is not None
                else f"step:{target_id}"
            )
        target = by_id.get(target_id)
        if target is None or target_id == step["id"]:
            raise PlanValidationError(
                PlanIssue(
                    kind=IssueKind.STRUCTURE,
                    message=f"步骤 {step['id']} 引用了不存在的前序步骤 {parsed.step_id}。",
                    step_index=i,
                    tool=step["tool"],
                    params=step["params"],
                    invalid_fields=("artifact_ref",),
                )
            )
        ancestors = transitive_ancestors(steps, step["id"])
        if target_id not in ancestors:
            raise PlanValidationError(
                PlanIssue(
                    kind=IssueKind.STRUCTURE,
                    message=f"步骤 {step['id']} 必须依赖步骤 {target_id} 才能引用其产物。",
                    step_index=i,
                    tool=step["tool"],
                    params=step["params"],
                    invalid_fields=("artifact_ref",),
                )
            )
        if target["tool"] not in _ARTIFACT_PRODUCERS:
            raise PlanValidationError(
                PlanIssue(
                    kind=IssueKind.STRUCTURE,
                    message=f"步骤 {target_id}（{target['tool']}）不会产出可引用的图片产物。",
                    step_index=i,
                    tool=step["tool"],
                    params=step["params"],
                    invalid_fields=("artifact_ref",),
                )
            )
        expected = _expected_artifact_count(target)
        if parsed.index is None and expected > 1:
            msg = (
                "要先生成多张候选供你挑选，还是只生成一张并直接适配尺寸？"
                if target["tool"] == "generate_marketing"
                else f"步骤 {target_id} 会产出多张候选，请先确定要采用哪一张或指定索引。"
            )
            raise PlanValidationError(
                PlanIssue(
                    kind=IssueKind.AMBIGUOUS_SOURCE,
                    message=msg,
                    step_index=i,
                    tool=step["tool"],
                    params=step["params"],
                    invalid_fields=("artifact_ref",),
                )
            )
        if parsed.index is not None and parsed.index >= expected:
            raise PlanValidationError(
                PlanIssue(
                    kind=IssueKind.INVALID_PARAMS,
                    message=(
                        f"步骤 {target_id} 预期产出 {expected} 张图，索引 {parsed.index} 越界。"
                    ),
                    step_index=i,
                    tool=step["tool"],
                    params=step["params"],
                    invalid_fields=("artifact_ref",),
                )
            )


def ready(steps: list[dict]) -> list[dict]:
    by_id = {step["id"]: step for step in steps}
    return [step for step in steps if _is_ready(step, by_id)]


def settle(steps: list[dict]) -> str:
    """根据步骤状态汇总整轮计划；被重规划替换的步骤不计入。"""
    statuses = [step["status"] for step in steps if not step.get("superseded")]
    if any(status in _OPEN for status in statuses):
        if any(status == WAITING for status in statuses) and not any(
            status in {QUEUED, RUNNING} for status in statuses
        ):
            return QUEUED
        return RUNNING
    if any(status == FAILED for status in statuses):
        return FAILED
    if any(status == CANCELED for status in statuses):
        return CANCELED
    return SUCCEEDED


def needs_confirm(steps: list[dict]) -> bool:
    return len([step for step in steps if not step.get("superseded")]) > 1


def cancel_remaining(steps: list[dict]) -> list[dict]:
    return [
        {**step, "status": CANCELED} if step["status"] in {PENDING, WAITING} else step
        for step in steps
    ]


def supersede_replaced(steps: list[dict], failed_id: str) -> list[dict]:
    """标记被重规划取代的失败步骤与待执行步骤，保留已成功步骤。"""
    replaced: list[dict] = []
    for step in steps:
        if step["id"] == failed_id:
            replaced.append({**step, "superseded": True})
        elif step["status"] in {PENDING, WAITING}:
            replaced.append({**step, "status": CANCELED, "superseded": True})
        else:
            replaced.append(step)
    return replaced


def _is_ready(step: dict, by_id: dict[str, dict]) -> bool:
    if step["status"] not in {PENDING, WAITING} or step.get("run_id"):
        return False
    deps = [by_id[dep] for dep in step["depends_on"]]
    if any(dep["status"] in _BLOCKED for dep in deps):
        return False
    return all(dep["status"] == SUCCEEDED for dep in deps)


def _cyclic(steps: list[dict]) -> bool:
    ids = [step["id"] for step in steps]
    incoming = {step_id: 0 for step_id in ids}
    outgoing: dict[str, list[str]] = {step_id: [] for step_id in ids}
    for step in steps:
        for dep in step["depends_on"]:
            outgoing[dep].append(step["id"])
            incoming[step["id"]] += 1

    queue = [step_id for step_id, count in incoming.items() if count == 0]
    seen = 0
    while queue:
        node = queue.pop()
        seen += 1
        for nxt in outgoing[node]:
            incoming[nxt] -= 1
            if incoming[nxt] == 0:
                queue.append(nxt)
    return seen != len(ids)
