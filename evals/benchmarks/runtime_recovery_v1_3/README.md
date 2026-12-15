# 修图智能体 1.3 轮实验与交付报告｜受控语义重规划确认卡

本轮将 1.2 轮提出的「受控语义重规划确认卡」落地为真实产品能力（修改 `backend/app/agent/reflection.py`、`backend/app/agent/graph.py`、`backend/app/schemas/agent.py`、`backend/app/services/agent.py`，新增 `backend/tests/test_semantic_confirm_card.py`），完整保留 1.1 轮 B 确定性快路径与执行可靠性机制，未修改 `runtime_recovery/`、`runtime_recovery_v1_1/`、`runtime_recovery_v1_2/` 任何旧文件。

## 一、源码指纹与产物清单

- 开工前基线 A 指纹：[baseline_a_fingerprint.json](baseline_a_fingerprint.json)（124 个文件，SHA-256 `979834735e8105078ced4efb75bfbd1ac99460a3caab634a196c02b4507bcfd6`）
- 改造后 1.3 轮指纹：[after_v1_3_fingerprint.json](after_v1_3_fingerprint.json)（125 个文件，SHA-256 `2bc18308de4ca0618bd04b6500e4db8404891f7d489a7739c94ddd46488bd94a`）
- 确定性基线复现（开工前 1.1 轮 B）：[baseline_deterministic_v1_3.json](baseline_deterministic_v1_3.json)（`sanity 2/2`、`semantic_core 0/8`、含 `c06` 误报成功）
- 四臂离线探针产物（0 付费）：[probe_offline_4arm_v1_3.json](probe_offline_4arm_v1_3.json)
- 在线 DeepSeek Flash 最小 3 题 smoke（`c01 / c06 / c08`）：[probe_online_smoke3_v1_3.json](probe_online_smoke3_v1_3.json)（`newRequests=3`，估算 `0.054` 元）
- 在线 DeepSeek Flash 全量 10 题结果：[probe_online_full10_v1_3.json](probe_online_full10_v1_3.json)（`newRequests=10`，估算 `0.18` 元；累计在线 13 次约 `0.234` 元）
- 旧 20 题四组（`A/P/E/B`）与 PIE 160 零退化产物：[legacy_dev_v1_3.json](legacy_dev_v1_3.json)、[legacy_holdout_v1_3.json](legacy_holdout_v1_3.json)、[legacy_pie_v1_3.json](legacy_pie_v1_3.json)

## 二、四臂对照汇总（基于 1.2 轮冻结 `cases.json`）

| 臂名 | 门控与模式 | `sanity` (2) | `semantic_core` (8) | 误报成功 | 语义确认卡数 | 未确认零副作用 | `newRequests` |
|---|---|---:|---:|---:|---:|---|---:|
| `fixed_stub` | 纯确定性门控（与 1.2 一致） | `2 / 2` | `0 / 8` | `0` | `0` | `True` | `0` |
| `deterministic_rule` | 20 行确定性规则（快路径不动） | `2 / 2` | `0 / 8` | `1`（`c06`） | `0` | `True` | `0` |
| `semantic_channel_ideal_stub` | 1.3 分层 + 确认卡（理想桩） | `2 / 2` | `8 / 8` | `0` | `8` | `True` | `0` |
| `model`（真实 DeepSeek Flash） | 1.3 分层 + 确认卡（在线） | `2 / 2` | **`7 / 8`** | `1`（`c01` 漏尾） | `8` | `True` | `10` |

## 三、复现命令

```powershell
Set-Location 'D:\面试项目\ai-picture-editor\backend'
$py = '.\.venv\Scripts\python.exe'
$v13 = '../evals/benchmarks/runtime_recovery_v1_3'

# 1. 四臂离线探针（0 付费）
& $py -X utf8 -B "$v13/probe_v1_3.py" --out "$v13/probe_offline_4arm_v1_3.json"

# 2. 受控在线 DeepSeek Flash 探针（--max-calls 硬上限 <= 20，需 DEEPSEEK_API_KEY）
# 先 3 题 smoke：
# & $py -X utf8 -B "$v13/probe_v1_3.py" --send --max-calls 3 --arms model --cases c01 c06 c08 --out "$v13/probe_online_smoke3_v1_3.json"
# 再全量 10 题：
# & $py -X utf8 -B "$v13/probe_v1_3.py" --send --max-calls 10 --arms model --out "$v13/probe_online_full10_v1_3.json"

# 3. 旧 20 题四组 A/P/E/B 与 PIE 160 零退化验证
$out = Join-Path (Resolve-Path '../evals/benchmarks/.work') ('recheck-v1_3-' + [guid]::NewGuid().ToString('N'))
& $py -X utf8 -B "$v13/verify_legacy_v1_3.py" --split dev --out "$out/dev.json"
& $py -X utf8 -B "$v13/verify_legacy_v1_3.py" --split holdout --out "$out/holdout.json"
& $py -X utf8 -B "$v13/verify_legacy_v1_3.py" --split pie --out "$out/pie.json"

# 4. 后端全量回归测试与静态检查
& $py -X utf8 -B -m pytest -q --basetemp="$out"
& '.\.venv\Scripts\ruff.exe' check app/agent/reflection.py app/agent/graph.py app/schemas/agent.py app/services/agent.py tests/test_semantic_confirm_card.py "$v13"
git diff --check
```
