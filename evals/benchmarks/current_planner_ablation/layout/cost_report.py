"""Render reconciled task-level statistics. This module does not contact providers."""

import csv
import json
from pathlib import Path
from cost_stats import estimate, call_metrics

HERE = Path(__file__).resolve().parent


def write_json(path, data):
    raw = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(raw, encoding="utf8")
    tmp.replace(path)


def fmt(value, decimals=6):
    return "不可估" if value is None else f"{value:,.{decimals}f}"


def pct(value):
    return "不可估" if value is None else f"{value * 100:.2f}%"


def interval(pair, scale=1, decimals=6):
    return (
        "["
        + ", ".join(fmt(scale * x if x is not None else None, decimals) for x in pair)
        + "]"
    )


def ledger(rows):
    path = HERE / "task_reconciliation.csv"
    fields = [
        "id",
        "arm",
        "split",
        "history",
        "passed",
        "ms",
        "calls",
        "plan",
        "repair_plan",
        "revise",
        "prompt",
        "hit",
        "miss",
        "output",
        "cny",
        "known_cny",
        "unknown_fees",
        "request_ids",
        "request_costs_cny",
        "source",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["split"], r["id"], r["arm"])):
            m = call_metrics(r["calls"])
            data = {
                k: r[k]
                for k in ("id", "arm", "split", "history", "passed", "ms", "source")
            }
            for key in (
                "calls",
                "prompt",
                "hit",
                "miss",
                "output",
                "cny",
                "known_cny",
                "unknown_fees",
            ):
                data[key] = m[key] if m[key] is not None else "unknown"
            for key in ("plan", "repair_plan", "revise"):
                data[key] = sum(c["path"] == key for c in r["calls"])
            data["request_ids"] = json.dumps([c["id"] for c in r["calls"]])
            data["request_costs_cny"] = json.dumps([c["cny"] for c in r["calls"]])
            w.writerow(data)
    return path


def strata(rows):
    groups = {"全部正式题": rows}
    scopes = {
        s: [r for r in rows if r["split"] == s]
        for s in sorted({r["split"] for r in rows})
    }
    groups.update(scopes)
    for name, scope in [("", rows), *scopes.items()]:
        label = (name + " · ") if name else ""
        multi = [r for r in scope if r["history"] > 0]
        if multi:
            groups[label + "多轮（≥1）"] = multi
        for h in sorted({r["history"] for r in scope}):
            groups[label + f"历史 {h} 轮"] = [r for r in scope if r["history"] == h]
    return {k: estimate(g) for k, g in groups.items()}


def render(rows, meta):
    groups = strata(rows)
    all_ = groups["全部正式题"]
    m = all_["arms"]
    main = all_["comparisons"]["C-A"]
    secondary = all_["comparisons"]["D-B"]
    quality = (
        "达到预设质量保持判据"
        if main["noninferior"]
        else "样本不足以按预设的 5 个百分点界限确认质量保持"
    )
    out = [
        "# 消息分层的每通过题成本 · 当前产品规划器",
        "",
        f"在相同契约和工具下，A 每通过题 ¥{fmt(m['A']['cny_per_pass'])}，C 为 ¥{fmt(m['C']['cny_per_pass'])}。关闭分层的观察成本差 C−A 为 **¥{fmt(main['off_minus_on_cny_per_pass'])}**，分层相对关闭布局的节省比例为 **{pct(main['relative_saving_vs_off'])}**。{quality}。",
        "",
        "## 整题与调用",
        "",
        "|组|通过 / 正式题|通过率|总费用 ¥|平均 ¥/题|¥/通过题|命中 / 未命中 token|调用|请求 P50 / P95 ms|整题 P50 / P95 ms|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, a in m.items():
        out.append(
            f"|{arm}|{a['passed']} / {a['tasks']}|{pct(a['pass_rate'])}|{fmt(a['cny'])}|{fmt(a['avg_cny'])}|{fmt(a['cny_per_pass'])}|{fmt(a['hit'], 0)} / {fmt(a['miss'], 0)}|{a['calls']}|{fmt(a['request_ms_p50'], 0)} / {fmt(a['request_ms_p95'], 0)}|{fmt(a['task_ms_p50'], 0)} / {fmt(a['task_ms_p95'], 0)}|"
        )
    out.extend(
        [
            "",
            "## 布局成本差与质量差",
            "",
            "费用差为关闭减开启；质量差为开启减关闭。每题四组一起重采样，费用以全组选中题的费用和除以通过数，包含失败题及修复。质量区间按预先约定的配对单胜概率精确界计算。",
            "",
            "|子集|比较（开/关）|配对题数|通过数 开/关|关闭后多付 ¥/通过题 [95%]|开启相对节省|成功率差 pp [95%]|",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name, g in groups.items():
        for key, c in g["comparisons"].items():
            off, on = key.split("-")
            a, b = g["arms"][on], g["arms"][off]
            out.append(
                f"|{name}|{on}/{off}|{c['pairs']}|{a['passed']} / {b['passed']}|{fmt(c['off_minus_on_cny_per_pass'])} {interval(c['cost_interval']['ci95'])}|{pct(c['relative_saving_vs_off'])}|{c['on_minus_off_pass_rate'] * 100:+.2f} {interval(c['quality_ci95'], 100, 2)}|"
            )
    it = all_["cost_difference_of_differences"]
    out.extend(
        [
            "",
            f"契约开启与关闭时的布局节省差 (C−A)−(D−B) 为 ¥{fmt(it['estimate'])}，四臂配对 95% 区间 {interval(it['ci95'])}。区间反映本批题的抽样不确定性。主比较有效费用重采样比例 {pct(1 - main['cost_interval']['undefined_fraction'])}，次比较 {pct(1 - secondary['cost_interval']['undefined_fraction'])}。各小分层的无定义比例另见机读结果。",
            "",
            "## 费用与延迟出现在哪一环",
            "",
            "|路径|A 次数 / ¥|C 次数 / ¥|C−A 总费用 ¥|B 次数 / ¥|D 次数 / ¥|",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for stage in ("plan", "repair_plan", "revise"):
        sub = {a: m[a]["by_path"][stage] for a in "ABCD"}

        def cell(a):
            return f"{sub[a]['calls']} / {fmt(sub[a]['cny'])}"

        gap = (
            sub["C"]["cny"] - sub["A"]["cny"]
            if None not in (sub["C"]["cny"], sub["A"]["cny"])
            else None
        )
        out.append(
            f"|{stage}|{cell('A')}|{cell('C')}|{fmt(gap)}|{cell('B')}|{cell('D')}|"
        )
    out.extend(
        [
            "",
            f"整题延迟 A−C 的 P50 差为 {fmt(main['task_ms_on_minus_off_p50'], 1)} ms，配对 95% 区间 {interval(main['latency_p50_interval']['ci95'], 1, 1)} ms。P95 差为 {fmt(main['task_ms_on_minus_off_p95'], 1)} ms，区间 {interval(main['latency_p95_interval']['ci95'], 1, 1)} ms。",
            "",
        ]
    )
    return groups, out
