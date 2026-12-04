# 全项目科研架构与模块导航

本文连接现有科研模块、数据流和文档。2026-11-11 的审阅为历史基线。2026-11-16 以 `1c201972cd790f68a0a61069f5304184c217d4ca` 为代码基准补充当时的状态记录。源码导航反映现行目录，各实验以原始 Source、冻结合同和封存证据为准。

## 1. 项目目标与科研问题

项目围绕七人、多日、文本狼人杀（Classic7），从可信游戏数据研究观察者认知，再研究如何合法消费认知预测开展决策、语言行动和策略评价。默认 Canonical Collection 是数据生成路径；下游策略研究通过显式 opt-in 接入，不自动改变默认玩法。

需要区分以下对象：

- **真实狼人身份**是模拟器中的隐藏真值，不是 ToM 要直接预测的监督目标。
- **观察者主观怀疑**是该观察者在 PRE 时实际报告的怀疑集合，可能反映其合法私有认知。
- **ToM 怀疑质量 Q**只从公共结构化历史和观察者身份预测非自身席位上的相对怀疑质量，不是狼人身份后验或胜率。
- **社会状态与条件事件**分别由 Phase-2 的 θ 和 Observer-DTRS 的事件合同定义；二者及其估计量不能互换，也不能直接用 Q 代替。
- **行动风险与序贯决策**依赖明确的损失、行动和后果证据；**最终游戏胜率**是完整策略与游戏运行的结果，不能由认知指标或语言合规率直接推出。

## 2. 整体科研流程

下图中 `→` 表示数据或 Artifact 依赖，`⇢` 表示待开发的研究流程。

```text
5,800 局 Canonical → Release / Split
  ├─ 4,500 训练 + 300 验证 → Qwen3-ToM-Large Epoch 35
  ├─ 1,000 Independent Test + Epoch 35 → 正式预测与评价
  └─ 验证人口的公共 PRE → Qwen3.5 Baseline Development

1,500 局历史 Publication + Epoch 35 → 封存 Q
  ⇢ 候选下游开发与校准 ⇢ 新认知判断、策略与公平 Gameplay 对照
```

Publication 中的观察报告用于训练监督、离线标签或评价，不进入 Baseline Prompt。新下游研究可复用合法 PRE、Q 和 Canonical 记录。旧 Mapper、六损失和 Phase-2 策略按其原研究合同追溯。

## 3. 模块职责与输入输出

文档入口保留各自的协议、草案、归档或实现说明身份；被总览引用不代表获得新的科研资格。

| 模块 | 科研职责 | 主要源码位置 | 核心输入 | 核心输出 | 当前科研状态 | 合同／证据入口 |
|---|---|---|---|---|---|---|
| Game Runtime | 装配 Classic7、Agent与Backend，执行唯一权威游戏循环 | [game_runtime.py](../werewolf/game_runtime.py)、[envs](../werewolf/envs/)、[agents](../werewolf/agents/)、[backends](../werewolf/backends/) | 游戏配置、合法角色观察及显式研究hook | 权威动作、公共事件和游戏终点 | Runtime归属整理已完成；根run_random仅保留薄导出 | [模块职责](repository_structure.md)、[采集合同](collection_contract.md) |
| Canonical Collection | 记录因果合法的公共历史、采集来源并发布可信证据 | [canonical_collection](../werewolf/canonical_collection/)、[artifact_io](../werewolf/artifact_io/) | Collection Plan、Runtime及Recorder证据 | PRE、观察报告、Bundle、Ledger、失败证据 | 可信数据基础设施已实现；具体采集完成以原产物为准 | [采集合同](collection_contract.md)、[数据生命周期](research/data-acquisition-preprocessing.md) |
| Development Publication | 验证并发布 Development 人口与整局划分，隔离受限角色信息 | [Publication V1](../werewolf/development_publication.py)、[V2](../werewolf/development_publication_v2.py)、[Split](../werewolf/canonical_split.py) | 已验证 Collection、预定划分规则 | 公共 Publication、Fold、受限 Role Sidecar | V1/V2 合同并存；不是两个任意互换的数据入口 | [数据生命周期](research/data-acquisition-preprocessing.md) |
| Observer-ToM | 建模 observer-specific 非自身怀疑质量 | [werewolf/tom](../werewolf/tom/) | 公共 PRE、观察者、合法训练监督与人口掩码 | Checkpoint、冻结 Q、认知评价 | 现行正式模型为 Large Epoch 35；旧 OOF 和 Final Fit 按冻结来源追溯 | [ToM 合同](tom_contract.md)、[历史 Qwen3 Final Fit](qwen3-final-fit.md) |
| TomBaseline | 在共同公共观察任务上比较通用模型与专用 ToM | [werewolf/tom_llm](../werewolf/tom_llm/) | 正式 Canonical Split、公开 PRE、Qwen3.5、离线 Reference | 模型预测、Run / Seal、配对分析 | 新版只开放 Development；历史 V1/V2 保留原证据 | [现行操作说明](operations/tom-llm-unified.md)；历史实验仍用原 Source 合同 |
| Observer-DTRS | 条件事件估计、认知风险与合法 PRE 推理 | [werewolf/observer_dtrs](../werewolf/observer_dtrs/) | PRE、Q、离线事件标签 | 条件概率、判断与审计证据 | D1–D4 旧研究按冻结来源追溯；新三支定义与运行工作流待冻结 | [D1 事件](research/observer-dtrs-v1-d1a.md)、[D2 结果归档](research/observer-dtrs-v1-d2-results.md)、[D3 方法草案](research/observer-dtrs-v1-d3a-protocol.md)、[D4 工程](research/observer-dtrs-v1-d4c2b2-resident-service.md) |
| 历史 Phase-2 Mapper | 从 Q 和合法竞争状态构造 R2，估计社会状态 score | [offline.py](../werewolf/interventions/offline.py)、[mapper/runtime.py](../werewolf/interventions/mapper/runtime.py) | 离线 OOF Q / 标签；运行时 Final Q 与合法状态 | Mapper、p_tilde score panel | 保留冻结 M3 读取及推断；旧 Study 和拟合入口已退役 | [离线数据合同](research/phase2-offline-data-contract.md)、[当前导航](research/phase2-current-status.md) |
| 历史 Terminal / Probe / Router | 终止行动后果、固定序贯策略及游戏级策略比较 | [online/runner.py](../werewolf/interventions/online/runner.py)、[gameplay.py](../werewolf/interventions/gameplay.py) | 冻结预测器、Mapper、合法机会、实验 Plan 与 Ledger | Assignment、日终后果、ITT、完整游戏结果 | 历史 Terminal 与 Probe ITT 已归档；固定 Router 工程仍可追溯 | [Terminal 协议](research/phase2-terminal-estimator-protocol-v1.md)、[Probe 协议](research/phase2-probe-policy-protocol-v1.md)、[Router 合同](research/phase2-router-v1-contract.md) |
| Language / Speech | 采集期 V1 语义感知，以及下游预定行动的语言实现、独立解析和验证 | [V1 发言实现](../werewolf/speech/realization.py)、[V1 提交流程](../werewolf/speech/commit_workflow.py)、[Phase-2 验证流程](../werewolf/interventions/language/verified_speech.py) | 合法观察、原始公开发言或冻结行动 Plan | V1 注释或经验证的行动发言、审计 | V1 发言与 Phase-2 干预使用各自的验证合同，提交复用 Canonical Recorder | [采集合同](collection_contract.md)、[Action 合同](research/phase2-action-contract-v1.md) |
| Strategy 与规划研究 | 候选生成、反事实续接、受控评分与行动选择 | [werewolf/strategy](../werewolf/strategy/) | 合法 PRE、视角及 Q | 候选、受控评分及策略意图 | 现行 Gameplay 保留 MultiMind 发言规划入口，历史人工 UCT 原型按 Git Source 追溯 | [动态规划研究](research/observer-dtrs-dynamic-planning-phase1.md)、[情境发言原型](research/observer-dtrs-contextual-speech-prototype.md) |
| Evaluation / Reporting | 按各任务固定人口和终点进行评分、统计及可视化 | [tom/reporting.py](../werewolf/tom/reporting.py)、[baseline_analysis.py](../werewolf/tom_llm/baseline_analysis.py)、[统计脚本](../scripts/) | 对应任务的封存预测、标签、Assignment 或游戏结果 | 认知指标、配对统计、ITT、游戏结果报告 | 实现存在不代表每份正式报告已生成 | [ToM 合同](tom_contract.md)、[Baseline 操作](operations/tom-llm-unified.md)、[Phase-2 导航](research/phase2-current-status.md) |
| scripts 入口 | 操作命令、实验装配和分析 | [scripts](../scripts/) | 显式参数、配置和对应科研资产 | 运行或分析产物 | 发言流程、Campaign 共享输入和 ToM 单局读取由正式包维护。脚本保留实验专用支撑代码 | [入口与库清单](repository_structure.md#operator-and-research-entrypoints) |

## 4. 各研究阶段的当前状态

<a id="current-research-assets"></a>

### Current Research

服务器研究资产根目录为 `/data/yuxiao/Untrusted_Network_Simulation`。表中路径相对于该根目录。

| 用途 | 资产与身份 |
|---|---|
| 唯一正式采集与划分 | `canonical/paper-canonical-qwen35-9b-5800-v1`，对应 `releases/paper-canonical-qwen35-9b-5800-v1-release-v1` 和同名 Split。5,800 局划分为 4,800 局 Development 和 1,000 局 Independent Test。 |
| 正式训练输入 | `publications/paper-canonical-qwen35-9b-5800-v1-release-v1-development`。训练 Run 将 Development 的 4,800 局划分为 4,500 训练和 300 验证。 |
| 正式 ToM 模型 | `training/qwen3_large/paper-qwen3-tom-large-4500-300-v1/checkpoints/35`，使用 `temporal/paper-qwen3-tom-large-4500-300-v1`。模型为 Qwen3-ToM-Large Epoch 35，Checkpoint Manifest 摘要为 `6229037415e6aec74f3e615f3f4838f269a6ff1634b6bd9e83dbd291b9ef1609`。 |
| 正式独立评价 | `paper-studies/evaluations/independent-test` 内的预测和评价绑定 Epoch 35 与正式 1,000 局 Split。 |
| 当前 ToM Baseline | Qwen3.5 Development 方案从 Epoch 35 绑定的验证人口抽取 30 局，比较 Raw/Structured 与 Probability/Weight。仓库已准备入口，正式 Test 方案拟复用 Epoch 35 Prediction Seal。见[现行操作说明](operations/tom-llm-unified.md)。 |
| 候选下游开发与校准人口 | 已恢复至 `publications/paper-development-qwen35-9b-1500-v1`。其成员与 Epoch 35 的训练、验证和正式 Test 在 Game ID、实际 seed 和 Bundle 摘要上均无交集。该人口已用于多轮下游研究，早期架构探索是否参考过它仍无法完全证实。 |
| 候选通用预测 | 已恢复至 `dtrs/final-tom-epoch35-development-q`，绑定原 V1 Publication 中 1,500 局的 5,835 个狼人发言 PRE。现有 Reader 可直接读取这两项资产，输出为 7×7 观察者怀疑分布。 |
| Epoch 35 成对 Gameplay | `gameplay_ablations/paper-tom-gameplay-ablation-epoch35` 及 `gameplay_ablations/paper-tom-gameplay-ablation-epoch35-analysis` 记录独立生成的 Wolf-NoToM / Wolf+ToM 配对对局。沿实验自己的 Plan、人口和赢家证据解释结果。 |

1,500 局和 5,800 局使用同一 Qwen3.5-9B 模型快照、`strict_classic7` 提示词配置及 V1 PRE、观察报告和公开记录合同。两套采集的 Source Revision 不同，Publication 分别采用 V1 和 V2。1,500 局 Q 的 day 1–4 均落在 Epoch 35 已训练的时间编码域内。归档中的 E1、Mate、六风险及发言后果结果属于已用人口上的方法证据，能否复用由新研究决定。

### Active Development

- 新三支决策的事件、损失、阈值及工作流待确定，候选人口是否用于拟合或校准须由新协议预先指定。
- H0 投票解耦、轻量 Epoch 35 进程内推理接口仍待开发。现有 Capsule、Broker 和合法 PRE 读取保留各自身份及 Scope。
- 公平 Gameplay、发言输入对照及同参数量主干消融的分组与正式执行条件待冻结。已有配对 Gameplay 证据沿原合同解释。

<a id="historical-research-assets"></a>

### Historical Research

- 旧 1,500 局 Canonical、ToM Study、Experiment A、Backbone、Final Fit 和两份旧 Capsule 均在 `archive/legacy-1500/`。旧 300 局默认 Campaign 已归入旧 300 V2 元数据档案。服务器 `archive/research-asset-paths.md` 保留移动历史及 2026-12-04 纠偏后的有效路径。历史复核使用冻结 Reader 所需的原路径和原 Source。旧 ToM Study、Backbone V1 准备、旧 Qwen3 Final Fit 训练和独立对照统计入口已退出 Mainline。历史 Baseline 的 OOF Reference 仅按原封存合同追溯，5800 局 V2 的评价人口与 Epoch 35 Independent Test 由各自合同确定。四组旧训练归档保留终点、日志及 Manifest，已精简中间 Checkpoint 载荷，因而无法从被精简的中间点精确续训。
- `archive/legacy-1500/mixed-lineage/dtrs/` 保存旧 3.43M Final-ToM 在新版 Development 和 Test 上的预测 `final-tom-development-q`、`final-tom-test-q`，以及十项旧拟合、风险、认知价值和 Matrix 可行性产物。同一路径下，Epoch 35 在 1,500 局上的 `report-state-epoch35-probability`、`report-state-epoch35-teammate`、`report-state-epoch35-six-risk` 和 `speech-consequence-epoch35-replay` 仍按原折外／留出评价及事实回放的证据边界使用。旧 Matrix 原位续跑须按冻结来源恢复 E1、Mate 和六风险。既有封存结果保留原历史身份。
- 旧 D1 数据构建、D2 嵌套拟合、D3 六损失批量运行及 D4 Shadow 装配已退出 Mainline。2026-11-16 的 1,500 局 OOF EQ1/EQ0 候选位于 `archive/legacy-1500/dtrs/final-d2`，保持原拟合 Source 和 Artifact。其 Final-Q 迁移评价尚无完成记录。历史认知分析仍可使用合法分区与封存 Reader。
- 旧 Report-Event 拟合与 Test 评价、Team-Event 分析和使用旧标定的 Matrix 动作选择均按原冻结人口复现。对应入口为 [Report-Event 拟合](../scripts/fit_observer_dtrs_report_event.py)、[Report-Event Test](../scripts/run_observer_dtrs_report_event_test.py)、[Team-Event](../scripts/analyze_observer_dtrs_team_event.py) 和 [动作选择](../scripts/evaluate_observer_dtrs_action_selection.py)。这些入口对应的旧结果仅供历史复核。
- 旧 1,500 局 Mapper Development、M3 Final Mapper 和 Smoke V1–V3 已归入 `archive/retired-methods/phase2/paper-studies/`。Terminal、Probe 的独立执行和 ITT 统计入口已退出 Mainline，证据仍按各自冻结来源查阅。运行复现所需的原路径及证据关系见 [Phase-2 导航](research/phase2-current-status.md#phase2-historical-custody)。
- 旧十四类发言动作、3×3 Matrix、固定 Router，以及人工 UCT、S1a 等规划原型按原 Source 复核。退役前源码可由 `archive/pre-research-retirement-20261202` 追溯。历史三模型 Baseline V1/V2 保留各自原始 Seal。
- Matrix-3WD Epoch 35 原跑 **159/204**，独立重复 **174/208**。两次运行各自保留 Plan 和失败记录。**197/209（94.26%）**来自根据原结果选择败局和执行失败场景的探索性重跑及拼接，已退出正式胜率表和聚合。原始重跑材料位于 `archive/retired-methods/matrix-3wd-epoch35-rerun/`。

## 5. 重要信息与方法边界

1. **公共 PRE、合法私有视角、Gold 分开。** ToM 与 Baseline 的公共输入不包含角色真值、监督或未来事件。游戏角色可使用其实际合法收到的私有观察，但不能从 Role Sidecar 或环境完整角色表补造策略视角。模拟器执行规则所需真值不等于 Agent 可见信息。
2. **OOF 与 Final Fit 分开。** OOF 用于 Development held-out 评价及相应离线消费者；Final Fit 预测器用于其合同允许的合法 PRE 推断。二者不替换来源，也不把在线策略结果当作 OOF 认知评价。
3. **V1 概率与 V2 集合分开。** Baseline V1 输出非自身概率分布，V2 直接输出怀疑集合并以集合端点为主，二者不是统一输出协议。原始空集与全六席集合不能从相同的均匀质量反推；解析、失败处理和补充概率评价分别服从原协议。
4. **Q、事件概率、score、条件风险与长期价值分开。** ToM Q 是 observer-specific 怀疑质量；D2 概率针对 D1 的支持命中事件；Mapper p_tilde 是社会状态 score，没有外部 calibration，不能解释为行动成功率。Terminal 条件风险针对预定分配策略下日终参考损失的条件均值；长期策略价值还取决于后续政策和完整游戏终点，不能与前述量互换。
5. **认知判断、语言行动与序贯规划分开。** D3 的 POS/BND/NEG 是认知判断区域；Phase-2 的 PUSH/PROBE/REDIRECT 是语言行动或策略，二者不能直接一一对应。D3 六损失及规范性成本下的静态风险比较不证明已识别真实语言行动损失。Terminal reduced-form risk 不是经典六损失；固定 PROBE→REDIRECT regime 与 Immediate Redirect 的比较也不是全局价值最优规划。
6. **语言执行与政策效果分开。** Actor 实现预定行动，Parser / Verifier 验证表达；合规发言不保证投票改变或胜率提高。语言失败及不依从按所属实验保留，不改成成功执行。
7. **日终后果与完整 GAME_RESULT 分开。** Terminal / Probe 的日终终点不能替代整局策略评价；相同 seed 不保证相同 PRE，现有 Router 合同不提供严格 paired counterfactual replay。
8. **冻结 Source 与开发 HEAD 分开。** 旧实验继续绑定原始 Source、协议、路径和摘要。后续入口、重构或总览不重签旧 Artifact，也不保证当前分析入口直接兼容旧 Run 格式。

## 6. 权威文档导航

- **科学定义与模块归属**：[CONTEXT](../CONTEXT.md)、[Phase-1 架构](architecture.md)、[当前模块职责与Phase-1分工](repository_structure.md)。Phase-1架构不是完整的后续模块清单；CONTEXT中关于gameplay不属范围的表述按Phase-1语境理解，不用来否定后续opt-in研究。
- **数据与认知建模**：[采集合同](collection_contract.md)、[ToM 合同](tom_contract.md)、[Qwen3 Final Fit](qwen3-final-fit.md)。后续 Backbone 和 paired 研究仍遵守各自冻结合同，不能把某一图或训练参数推广到全部模型。
- **当前 Baseline 操作**：[统一操作说明](operations/tom-llm-unified.md)；该说明区分当前执行合同与历史实验，不授予旧 Run 新身份。
- **历史 Phase-2 合同与复核**：[代码与资产导航](research/phase2-current-status.md)、[Router-v1 合同](research/phase2-router-v1-contract.md)。Terminal、Probe 及各模块的专用协议见模块表。
- **开发与历史来源**：[项目协作入口](../AGENTS.md)、[开发规范](development-guidelines.md)、[分支历史快照](BRANCHES.md)。本总览不替代这些约束。

历史文档继续保留原有实验、方法、失败和证据范围；总览不覆盖或改写它们。阅读状态时区分文档的快照日期、用户交接与实际封存证据；缺少最新证据的事项保留待确认，不据旧草案推定当前结论。
