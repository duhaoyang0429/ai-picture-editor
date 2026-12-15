# 窗口 3 · 当前修图规划器的消息布局成本消融

本实验问的是，在当前产品保留 Few-Shot、一次性规划规则、工具和校验的条件下，将动态信息放回 system，每通过一道规划题要多付多少钱。主比较取 C−A，契约关闭时另算 D−B。使用窗口 2 的共享快照 `14b006d17b39b71a1a75197a8c18520bcd9d880a8f8b278b061efd3a707af72b`，包含未提交的产品改动，单独检出 HEAD 无法复现它。[共享清单](../shared/snapshot.json)

## 代码映射

|环节|2aa20b9 → 7e2183c 的实际变化|当前产品及本次处理|
|---|---|---|
|底层会话与历史窗口|服务查询一直按 session_id 读取最新 5 轮，再倒回时间正序。每条问答折叠空白、截取 120 字并视情况加省略号。无回复占位和执行失败标记也已存在。提交将 memory_of 的返回值从带「用户/助手」标签的多行字符串改为问答元组列表；空历史从空串改为列表。|两臂都读取当前服务的同一个 memory_of 输出。只有在构造 C/D 请求时才转为角色标签文本。产品 respond 先取 describe、memory_of 再调 graph.run；已知题执行器则把题单里的 context、memory、document 传给同一个 graph.run。[服务实现](../../../../backend/app/services/agent.py) · [题级执行器](../../../../backend/app/eval/agent_runner.py)|
|规则、权限和顺序|父版 _SYSTEM.format 把画布放在历史前，全部在 system，本轮目标单独作为 user。提交同时修改规则，明确画布事实优先级和外部数据边界；静态 system 之后依历史真实角色排列，当前画布与目标移至尾部 user。|以当前 PLANNER_SYSTEM.template 为静态规则源。C 原样保留 A 的整段规则、一次性契约和五组示例，画布追加到其后，历史排在画布后、本轮目标前。D 只在窗口 2 的契约关闭文本上做相同布局变换。[当前提示词](../../../../backend/app/prompts/planner.py)|
|转义与可见事实|提交加入 _wrap_data，对画布和初次规划的本轮目标添加 XML 边界并转义同名标签。历史问答保持原有文本。|两臂共用当前 isolation._wrap_data，画布、原目标、失败标记及修复提示均取自同一调用。历史不额外处理。修复与 revise 使用各自原生 notice，保留原生调用点的包装行为。[边界与角色构造](../../../../backend/app/agent/isolation.py)|
|三条规划路径|初始 _plan、规划校验后的 _repair_plan、执行失败后的 revise 原先各自插值，提交将三处集中到 _build_messages。测试同步改查 user 尾部的画布、独立历史、静态 system、转义，以及修复/重规划对前缀的复用。|三个调用点今天仍汇入 graph._build_messages。当前函数调用 isolation.build_messages 产生原生角色。实验补丁只改这个构造函数及其导入。_verify、一次可修复问题的路由、修正后的再校验和防漂移检查都走快照原代码。[规划图](../../../../backend/app/agent/graph.py) · [回归测试](../../../../backend/tests/test_agent.py)|
|工具与传输|这些文件中的历史布局提交没有重新定义工具或改变供应商解码设置。|原生 planner 使用 SPECS 顺序绑定工具 schema，剔除 agent_hidden 参数；沿用共享实验配置 deepseek-flash、温度 0、关闭思考。核对整个准备发送的 JSON，含完整 tools、顺序、调用选项及所有消息。[原生绑定](../../../../backend/app/agent/llm.py)|

历史证据可在仓库根目录用 `git diff 2aa20b9 7e2183c -- backend/app/agent/graph.py backend/app/services/agent.py backend/tests/test_agent.py` 重查。面试材料 06 的问题 1 用于定位当时的设计动机。本文没有把材料中的缓存数字带入结果。

## 给窗口 2 的布局补丁

布局开关采用**隔离副本是否应用补丁**的方式。A 保持原样，B 只用契约补丁，C 只用布局补丁，D 同时用两份补丁。布局补丁读取 graph 当时的 _SYSTEM，契约补丁修改 prompts/planner.py，两者可组合。以隔离副本根目录为 cwd 对 C/D 执行 `git apply --ignore-space-change <layout-off.patch 的绝对路径>`。[只关分层的最小 diff](layout-off.patch) · [窗口 2 的契约 diff](../contract/contract-off.patch)

角色改变（历史 user/assistant 及画布进入 system）、先后顺序改变（画布先于历史）、序列化改变（新增边界换行及中文角色标签，空历史显示「（无）」）。本轮目标/修复说明继续作为 user。成本差归于上述整套布局；其中含序列化引入的输入 token 差与可能发生的修复次数变化。

## 离线核验与复现

```powershell
backend/.venv/Scripts/python -B evals/benchmarks/current_planner_ablation/layout/verify.py
```

核验器先复核共享 archive 和各文件 SHA-256，再临时解包五个副本（原生对照、A/B/C/D）。各臂共读一个 SQLite 会话库，用真实 memory_of 执行 SQL；库内含六轮人工编写的无身份信息记录，用于检验去掉最早一轮、空白折叠、截断、空答复及失败标记。画布通过产品 describe 生成，资产和选区读取由固定夹具提供。另有空会话，以及共享快照已知题 `multi_split_then_flip_subject` 的原生请求。代表会话只用于请求审查，不进入正式题单或分母。

产品客户端完成消息和工具 schema 的 HTTP JSON 序列化后，在绑定的 OpenAI SDK 异步 HTTP 客户端实例的 send 截获。SDK 在本机使用 httpx2，单独替换 httpx.AsyncClient.send 无法覆盖它。调试时一次占位凭据请求返回 HTTP 401，无模型输出或 usage；此后改为精确实例拦截并将代理指向本机不可用端口。最终核验的所有模型响应均在本地构造。用无效翻转枚举驱动真实 verify → repair_plan → verify，另显式调用 revise 核验其请求体。正式规划工作负载中 revise 是否发生，应从窗口 2 的真实记录单列。

[五轮会话对照](five-turn.md) · [全量请求哈希与夹具事实](requests/audit.json) · [空历史 A](requests/empty-A.json) · [空历史 C](requests/empty-C.json) · [预先固定的分析口径](protocol.md)

正式费用、质量、已知 26 题和留出集的分母以窗口 2 的同一题单及四组原始 usage/得分为准。既有 24 对 BFCL 报告是独立实验。
