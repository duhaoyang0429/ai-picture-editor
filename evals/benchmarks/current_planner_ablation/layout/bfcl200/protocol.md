# BFCL 200 · 冻结产品消息构造路径的 A/C 对照

正式集为 BFCL v4 multi_turn_base 全部 200 题，400 段新的在线对话。主行报告全体；复验 24 题的 ID 取自旧 prefix_layout/run/summary.json，余下 176 题单列。分别在两层内部预先平衡 A/C 先行数，再以 seed 72183 打乱题序。每块八题，题内两臂顺序执行，题间最多八条对话并发。仅在窗口 2 的 shared/W2_COLLECTION_DONE.json 存在后启动同账号的付费冒烟与正式调用，无额外预热。服务端共享缓存无法确认已清空。

最终展示按用户后续要求仅汇总全量 200 题。上述分层记录保留作题序与采集溯源。

## 产品路径与 BFCL 适配

- 以 shared/snapshot.json 的 snapshot_root 为唯一源码基底，验证冻结的 backend 文件。A 直接调用该快照 app.agent.graph._build_messages；C 在隔离副本只应用 layout/layout-off.patch 后调用同一函数。均由 LangChain 的 convert_to_openai_messages 产生 API 消息。两组保留完整 PLANNER_SYSTEM.template（含一次性契约和五组示例）。在两组静态 system 的最前方加同一条领域说明，令 BFCL 工具目录定义可服务范围；修图专用路由仅在同名工具存在时适用。详见脚本中的 DOMAIN 原文。产品构造器决定状态与历史的位置、角色与文本封装。
- 官方原始用户指令整体送入产品 _wrap_data("user_goal", ...)。跨轮记忆使用同一底层模拟会话，取已完成最近 5 轮的用户目标及助手最终文本；用冻结产品 services.agent._clip 的 120 字规则和原生无回复占位。本轮任何工具执行出错，在存入历史时附产品失败标记。模拟器代替产品 SQL 会话存储。当前轮工具调用及响应完整保留原生 assistant(tool_calls)/tool 消息，以调用 ID 配对，接在构造器输出之后；下一次循环重建产品前缀。跨轮历史中的工具轨迹不伪装成人类问答。
- 画布位置接收 BFCL 的动态状态 JSON，包括轮号、步号及最近一批已向模型公开的工具返回。初始配置和参考答案不注入请求。领域适配不执行修图校验、图像工具或自动修图修复；改用固定版 BFCL 函数文档、模拟器与整题判分器。静态一次性契约两臂始终开启；BFCL 自身会提供真实工具结果，确实依赖返回值的步骤可在下一次请求处理。测量结论限定为这个公开工具任务适配。
- 冒烟输入由已有真实 C 臂轨迹重放产生，用 multi_turn_base_3 的第 2 轮、第 2 步，包含已完成的 1 轮历史及当前轮 cd 的真实工具返回。验证两臂的相同工具目录、历史原文、工具 ID/结果和不同布局，然后各向 DeepSeek 请求一次；冒烟结果不送入正式对话。正式 200 题不使用旧响应。对话网络断点以本轮请求体 SHA-256 验证并回放已成功响应，避免重复付费；失败、重试另行留痕。
- 主指标为本组所有正式对话的 usage 估算费用之和 / 官方整题通过数，含失败题全部已知费用；零通过写不可估。比较方向 C−A，百分比以 C 为基准。按完整题对 bootstrap 10,000 次、seed 42；质量差 A−C 的 95% 保守配对区间沿用 layout/protocol.md（两种单胜的精确界合成），下界达到 −5 个百分点才判质量保持。请求耗时记录在逐请求文件。单轮 21 次上限继承本仓库固定 BFCL 运行器，强退另列。
- 仅用 DeepSeek 文本端点 deepseek-flash，temperature=0、thinking disabled。沿用 2026-12-12 人民币空闲档价格：命中/未命中/输出每百万 token 分别 ¥0.02/1/4。原始 usage 缺失时不当零。费用未知的网络中断列在账目旁；账户余额变动并非逐请求账单。

## 复现与对账

从仓库根目录使用此前冻结环境所用的 backend Python。prepare 仅离线重建见证输入与题单；collect 在共享目录检查 W2 的专用完成标记，随后复用本轮已验证的请求哈希断点；audit_results 在新进程中按逐请求哈希重建全部消息，使用缓存中的原始响应重新执行模拟器和判分，验证 400 条对话后才写 W3_DONE。分析脚本不发起网络请求。余额文件的差额可能包括账号的其他活动，仅供同一时段核对。BFCL 官方模拟器、数据和判分源码的文件哈希沿用已核对过的 upstream.json。

```powershell
$d = 'evals/benchmarks/current_planner_ablation/layout/bfcl200'
$py = 'backend/.venv/Scripts/python.exe'
& $py -B "$d/native_run.py" prepare
& $py -B "$d/native_run.py" collect
& $py -B "$d/audit_results.py"
```

[BFCL 固定版本](https://github.com/ShishirPatil/gorilla/tree/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval) · [DeepSeek 计价](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/) · [本次计价快照](../pricing_terms.json) · [冻结快照](../../shared/snapshot.json) · [关闭分层补丁](../layout-off.patch)
