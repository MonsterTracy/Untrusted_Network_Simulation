# ToM Baseline 开发实验

现行 `uns tom-llm` 使用 BW100。LLM 预测观察者可能提交的成功报告所对应的期望嫌疑质量。输入只含同一 Canonical PRE 的公开事件、存活席和指定观察者。Raw 保留已发生的发言原文，Structured 使用封存 V1 动作并解释动作词典。空动作发言仍保留事件。

固定人口是原 Selection 的 30 局、360 个 PRE、2,068 个公开存活观察者。正式联合报告读取 1,456 条 Primary 和 1,063 条 NU。原四组历史实验及 Analysis 按各自原 Source 追溯。新 Run、Epoch 35 预测和报告使用独立目录及合同。

| 运行名 | 模型与条件 | 候选上下文／总生成上限 |
| --- | --- | --- |
| `raw-non-thinking` | Qwen3.5-9B Raw Non-thinking | 8,192／512 |
| `raw-thinking` | Qwen3.5-9B Raw Thinking | 8,192／2,048，待真实冒烟 |
| `structured-non-thinking` | Qwen3.5-9B Structured Non-thinking | 8,192／512 |

三组固定 Qwen3.5-9B Revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`。生成 Seed 1729 随实际解码配置封存。Selection Seed 1729 和 Bootstrap Seed 1729 是各自独立的字段。基础解码为 `temperature=0`、`top_p=1`、`top_k=-1`、`min_p=0`。Thinking 启用原生 `qwen3` parser、`include_reasoning=true` 和最终答案 xgrammar 约束。两种模式目前使用相同 120 秒 HTTP 超时参数。对比解释包含不同的总生成上限。

## CPU 准备和独立技术冒烟

取得对应授权后，在已同步且干净的正式源码下准备配置。复用[现有配置示例](../../configs/paper/tom-llm-operations.example.yaml)，将它复制到源码树外的 `bounded-weight-development.yaml` 与 `thinking-smoke.yaml`，确认真实模型、环境和 GPU UUID。两个配置的 `output_root` 分别为 `/data/yuxiao/TomBaseline-data/experiments/bounded-weight-development` 与 `/data/yuxiao/TomBaseline-data/experiments/thinking-smoke`。

下列 `CONFIG` 和 `SMOKE_CONFIG` 分别指这两个已批准配置的完整路径。CPU 准备用实际原生模板对全部公开任务核验输入预算。Non-thinking 最多 7,680 输入 token，Thinking 候选最多 6,144。任何超限都阻止该合同发布，保留原全量人口。每组核对共同公开行摘要 `98838cf4aa619bb83e6ac6d46d39d28223ec6e8cae86de17acc6b4ca90492d47`，各条件的任务摘要和 Wire 则按实际条件绑定。

```bash
uns tom-llm --config "$SMOKE_CONFIG" prepare --run-id raw-thinking --smoke
uns tom-llm --config "$CONFIG" prepare --run-id raw-non-thinking
uns tom-llm --config "$CONFIG" prepare --run-id raw-thinking
uns tom-llm --config "$CONFIG" prepare --run-id structured-non-thinking
```

冒烟合同从独立公开 PRE 选择短、中、最长的输入，有其他公开阶段时补一条。技术冒烟需另行批准，真实验收包括 reasoning 分离、最终 JSON、正常停止、服务 token 记账与 Journal/Seal 完整性。冒烟 Seal 的 scope 为 `smoke`，不能进入 Development 报告。2,048 与 120 秒均须实测，增加预算或超时时间需先批准。独立 `thinking_token_budget` 尚待真实服务验证。

```bash
uns tom-llm --config "$SMOKE_CONFIG" run --run-id raw-thinking --execute-live
```

## Development 推理和恢复

通过技术验收并获授权后逐组执行，记录各命令返回的 Seal 摘要。每组复用其服务实例，保留进程归属及单 GPU 锁。以外层 `time` 记录含启动与关闭的单次壁钟时间，续跑时另记各段。

```bash
time uns tom-llm --config "$CONFIG" run --run-id raw-non-thinking --execute-live
time uns tom-llm --config "$CONFIG" run --run-id raw-thinking --execute-live
time uns tom-llm --config "$CONFIG" run --run-id structured-non-thinking --execute-live
```

```bash
uns tom-llm --config "$CONFIG" status --run-id raw-thinking
uns tom-llm --config "$CONFIG" stop --run-id raw-thinking --execute-live
uns tom-llm --config "$CONFIG" run --run-id raw-thinking --resume --execute-live
```

逐条原始响应保存在 Journal。通过模型、请求、响应外层及预算核验后才进入 Received。正和、全零和其他失败为三种互斥状态。已接纳的内容截断或无效被记为模型响应失败。外层失效保留原始证据并阻断完整 Seal。通信结果未知不自动重发。已持久化的合法原始回包可重新解析。正式 Seal 须覆盖全部计划任务。

## Epoch 35 公开预测及联合评分

加载已冻结的 Checkpoint 和绑定 Temporal 后，只对相同 360 个公开 PRE 各前向一次并封存七席。D 输出固定在配置根下的 `epoch35`。设 `RUN_ROOT` 为 Development 配置的输出根，`TEMPORAL` 为已核验的 Epoch 35 Temporal 目录。分别指定先前核对的三组 LLM Seal 和 Epoch 35 预测摘要。

```bash
uns tom-llm --config "$CONFIG" predict-epoch35 --temporal "$TEMPORAL" --device cpu
uns tom-llm --config "$CONFIG" report \
  --sealed-run "raw-non-thinking=$RAW_SEAL" \
  --sealed-run "raw-thinking=$THINKING_SEAL" \
  --sealed-run "structured-non-thinking=$STRUCTURED_SEAL" \
  --epoch35 "$RUN_ROOT/epoch35" --epoch35-digest "$EPOCH35_SEAL" \
  --output "$RUN_ROOT/analysis"
```

四份 Seal 及公开身份全部通过后才连接监督。输出五方法的 System、共同合法对照、各方法合法人口、补充正和人口、Public／Primary／NU 输出可靠性、效率和指定方向的逐局配对结果。合法全零与其他非法 System 替代都得到 Uniform，但分开计数。统一评分采用 `epsilon=1e-6`，并保留同人口 `epoch35_unmixed`。Bootstrap 使用 10,000 次整局重采样和 95% 点态区间。原 Independent Test 继续使用其专属身份及评分入口。
