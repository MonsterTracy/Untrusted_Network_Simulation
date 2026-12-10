# ToM Baseline 开发实验

## 六模型 Set 主实验

集合协议 `classic7_suspicion_set_prediction` 使用同一份冻结 Development 公开 PRE。六个本地 Raw 条件均预测指定观察者的主观嫌疑集合，协议配置显式声明 `raw-non-thinking`、`qwen3-raw`、`yi-raw`、`mistral-raw`、`glm4-raw` 和 `ministral-raw`。六模型合同和 Seal 都绑定集合协议，历史 BW100 配置及结果继续按原协议解释。

唯一的输出字段为 `suspects`。非空合法集合在支持席位上均分质量，空集合和全六席均映射为六席均匀，观察者自身为零。两类均匀集合分别统计。重复、自身或非法席位属于非法输出，只有 System 评分使用 Uniform 回退。vLLM 使用由同一候选 Schema 生成的 xgrammar 语法约束，保留合法集合的任意顺序。

集合配置为 `/data/yuxiao/TomBaseline-data/configs/set-based-development.yaml` 和 `/data/yuxiao/TomBaseline-data/configs/set-based-smoke.yaml`。分别使用独立的 `experiments/set-based-development` 和 `experiments/set-based-smoke`。每组冒烟使用同四条公开请求；正式组各 2,068 条。沿用下文的运行、恢复与 Epoch 35 操作。联合报告须提供配置声明的六份集合预测 Seal 和同人口 Epoch 35 Seal。

Gemma 与 Hunyuan 使用独立的 `set-based-expansion-smoke.yaml` 和 `set-based-expansion-development.yaml`，对应各自独立实验根。Gemma 使用纯文本模式、Triton attention 和显式非思考模板参数。固定 Hunyuan 模板不消费 Thinking 开关，保留原生模板和冻结消息，由同一集合语法约束输出。

扩展报告的六个 Run ID 预先固定为 `raw-non-thinking`、`qwen3-raw`、`mistral-raw`、`glm4-raw`、`gemma4-raw` 和 `hunyuan7b-raw`。前四组从原目录按批准的 Seal 摘要回读。报告重建新旧提交的 Source 文件摘要、校验旧模型参数与物理资产、再生成同人口公开请求并重放 Journal。评分提交的 `TomBaseline-Set-Compatibility` Git trailer 绑定经审阅的受控文件摘要。该兼容路径只用于报告，执行依旧要求与合同相同的 Source。

## 历史 BW100 实验

BW100 同样由 `uns tom-llm` 执行。LLM 预测观察者可能提交的成功报告所对应的期望嫌疑质量。输入只含同一 Canonical PRE 的公开事件、存活席和指定观察者。Raw 保留已发生的发言原文，Structured 使用封存 V1 动作并解释动作词典。空动作发言仍保留事件。

固定人口是原 Selection 的 30 局、360 个 PRE、2,068 个公开存活观察者。正式联合报告读取 1,456 条 Primary 和 1,063 条 NU。原四组历史实验及 Analysis 按各自原 Source 追溯。新 Run、Epoch 35 预测和报告使用独立目录及合同。

| 运行名 | 模型与条件 | 候选上下文／总生成上限 |
| --- | --- | --- |
| `raw-non-thinking` | Qwen3.5-9B Raw Non-thinking | 8,192／512 |
| `raw-thinking` | Qwen3.5-9B Raw Thinking | 8,192／2,048，待真实冒烟 |
| `structured-non-thinking` | Qwen3.5-9B Structured Non-thinking | 8,192／512 |

三组固定 Qwen3.5-9B Revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`。生成 Seed 1729 随实际解码配置封存。Selection Seed 1729 和 Bootstrap Seed 1729 是各自独立的字段。基础解码为 `temperature=0`、`top_p=1`、`top_k=-1`、`min_p=0`。Thinking 启用原生 `qwen3` parser、`include_reasoning=true` 和最终答案 xgrammar 约束。两种模式目前使用相同 120 秒 HTTP 超时参数。对比解释包含不同的总生成上限。

## CPU 准备和独立技术冒烟

取得对应授权后，在已同步且干净的正式源码下准备配置。已有 `bounded-weight-development.yaml` 和 `thinking-smoke.yaml` 继续使用。若从[多模型配置示例](../../configs/paper/tom-llm-operations.example.yaml)准备这两个配置，确认真实模型、环境和 GPU UUID，将 `report_runs` 设为本节三组。两个配置的 `output_root` 分别为 `/data/yuxiao/TomBaseline-data/experiments/bounded-weight-development` 与 `/data/yuxiao/TomBaseline-data/experiments/thinking-smoke`。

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

## 云端技术冒烟

以下 YAML 示例使用尚待批准的 `/data/yuxiao/TomBaseline-data/configs/api-smoke.yaml` 及独立输出目录。现有 Qwen 配置照常使用。云端合同只记录凭证变量名。模型元数据核验和技术冒烟分别授权，响应身份必须填写后续实测能明确绑定的准确值。示例中的输出 2,048、输入 8,000、HTTP socket 超时 120 秒及低推理档位均为技术候选。

```yaml
output_root: /data/yuxiao/TomBaseline-data/experiments/api-smoke
split: /data/yuxiao/Untrusted_Network_Simulation/splits/paper-canonical-qwen35-9b-5800-v1-release-v1
collection: /data/yuxiao/Untrusted_Network_Simulation/canonical/paper-canonical-qwen35-9b-5800-v1
checkpoint: /data/yuxiao/Untrusted_Network_Simulation/training/qwen3_large/paper-qwen3-tom-large-4500-300-v1/checkpoints/35
cloud_runs:
  - run_id: deepseek-raw
    provider: deepseek
    interface: chat_completions
    endpoint: https://api.deepseek.com/chat/completions
    request_model: deepseek-flash
    expected_response_identity: deepseek-flash
    history: raw
    reasoning: low
    input_token_budget: 8000
    max_output_tokens: 2048
    timeout_seconds: 120
    credential_env: DEEPSEEK_API_KEY
  - run_id: openai-raw
    provider: openai
    interface: responses
    endpoint: https://api.openai.com/v1/responses
    request_model: gpt-6.2-sol
    expected_response_identity: gpt-6.2-sol
    history: raw
    reasoning: low
    input_token_budget: 8000
    max_output_tokens: 2048
    timeout_seconds: 120
    credential_env: OPENAI_API_KEY
  - run_id: gemini-raw
    provider: gemini
    interface: generate_content
    endpoint: https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent
    request_model: gemini-3.8-flash
    expected_response_identity: gemini-3.8-flash
    history: raw
    reasoning: low
    input_token_budget: 8000
    max_output_tokens: 2048
    timeout_seconds: 120
    credential_env: GEMINI_API_KEY
```

DeepSeek 官方目录当前将 `deepseek-flash` 对应到 `DeepSeek-V4.1-Flash-1017`。这是目录中的当前映射。Wire 固定 `top_p=1`、`stream=false` 和 JSON Object，Thinking 初始档位为 low，不发送 `temperature`。

在同步干净 Source 后，用已有 `tom-llm metadata` 查询单家账户模型元数据。指定 `--run-id deepseek-raw` 只使用 DeepSeek 凭证，只发送 GET 模型查询。凭证目录及文件需由执行用户所有，权限分别为 700 和 600。已有对应环境变量优先，否则由 `--credentials` 的文件加载对应变量。其他两家凭证可留空，`prepare`、`status` 和本地 Qwen 均无需云端凭证。

```bash
cd /home/dell/yuxiao/Untrusted_Network_Simulation
PY=/data/yuxiao/envs/untrusted-network-simulation/bin/python
CFG=/data/yuxiao/TomBaseline-data/configs/api-smoke.yaml
KEYS=/data/yuxiao/TomBaseline-data/credentials/providers.env

# 账户元数据核验获批后
"$PY" -B -m werewolf.cli tom-llm --config "$CFG" --credentials "$KEYS" metadata --run-id deepseek-raw
```

冒烟 `prepare` 不读取凭证，只封存指定四条公开任务。合同已经存在时直接查 `status`，避免重新发布。三家复用同一批公开 PRE，以下只执行 DeepSeek 并要求另行获得真实调用授权。

```bash
# 仅当合同尚未发布
"$PY" -B -m werewolf.cli tom-llm --config "$CFG" prepare --run-id deepseek-raw --smoke
# 授权后真实执行
"$PY" -B -m werewolf.cli tom-llm --config "$CFG" --credentials "$KEYS" run --run-id deepseek-raw --execute-live
"$PY" -B -m werewolf.cli tom-llm --config "$CFG" status --run-id deepseek-raw
```

每组计划上限为 4，从已经锁定的短、中、最长和 PK 样本选择。认证或限流回复只有足够证据说明未执行时才可能显式 `--resume`，网络未知或损坏回包须先保留证据。云端没有本地 `stop` 服务，终止已发送的调用会产生待核验状态。任何冒烟 Seal 均禁止进入 Development 评分。

云端输入上限由配置声明，适配器按原生返回 usage 检查，技术冒烟尚无服务端预先 Token 计数。生成上限使用厂商原生字段。整组合同要求经批准的显式 `prepare --request-limit`，上限须覆盖整组，不裁剪实际评价人口。技术冒烟前，按请求上限与当前费率计算预算，另由研究者确认账户支出限制。运行报告汇总已观测 Token，未知缓存或推理细分保留缺失。使用 Journal 时间戳、原生 usage、适用服务档位与账单手动核算费用。原生总输出已经计入的 reasoning 不重复计价。

离线核算以每笔请求的计费时间、币种、费率生效日和档位为准：各互斥计费类 token 数乘对应每百万 token 价格，再除以一百万。DeepSeek 区分峰谷和缓存命中、未命中；OpenAI 分开普通输入、缓存读取与写入的实际档位；Gemini 区分普通、缓存输入和累计付费输出。账单未确认的请求数保留未知，发生未知执行状态时也单列可能费用。

联合 Development 报告使用单独获批的配置和运行目录。可保留默认三组 Qwen，或设 `report_runs` 为所声明的各运行 ID，为每组传一次 `--sealed-run RUN_ID=DIGEST`，并提供同人口的 Epoch 35 Seal。云端逐组核验模型合同，共享公开身份与评分口径。正式 Independent Test 仍使用其现有读取边界。

## 六个本地模型与三个云端模型

主比较使用[同一配置示例](../../configs/paper/tom-llm-operations.example.yaml)声明的九组 Raw BW100 条件。已有 Qwen3.5 非思考命令为 `raw-non-thinking`。其余本地运行名为 `qwen3-raw`、`yi-raw`、`mistral-raw`、`glm4-raw` 和 `ministral-raw`。Qwen3-8B 使用原生非思考参数，Yi、Mistral、GLM 和 Ministral 使用原生 Instruct/Chat。Qwen3.5 Thinking 可以继续使用独立目录。DeepSeek Flash 采用已验证的低推理档位和 8,192 生成预算。OpenAI 与 Gemini 的账户身份和技术配置待单独核验。

以下名称供同步后的干净源码使用。准备会在新输出根发布不可变合同；使用原有配置或其他运行根时，应保留原合同、Journal 和 Seal。Ministral 的 CPU 准备使用 vLLM 环境里的 Mistral Tekken 渲染器。GPU 服务加载 HF 索引列出的 BF16 分片，并使用纯语言模式。权重加载和真实响应另行验收。

```bash
cd /home/dell/yuxiao/Untrusted_Network_Simulation
ROOT=/data/yuxiao/TomBaseline-data
CFG="$ROOT/configs/multimodel-development.yaml"
SMOKE="$ROOT/configs/multimodel-smoke.yaml"
VLLM_PY=/data/yuxiao/envs/untrusted-network-simulation-vllm/bin/python
PY=/data/yuxiao/envs/untrusted-network-simulation/bin/python
KEYS="$ROOT/credentials/providers.env"
TEMPORAL=/data/yuxiao/Untrusted_Network_Simulation/temporal/paper-qwen3-tom-large-4500-300-v1
GPU_UUID=GPU-e8d88dbd-c81d-e4b4-5475-d0b226b41721
LOCAL=(raw-non-thinking qwen3-raw yi-raw mistral-raw glm4-raw ministral-raw)
LOCAL_SMOKE=("${LOCAL[@]}")

# 在确认路径和设备后独占创建配置，已有文件会拒绝写入。
(set -C; sed "s/GPU-REPLACE_WITH_ACTUAL_UUID/$GPU_UUID/" configs/paper/tom-llm-operations.example.yaml > "$CFG")
(set -C; sed 's@/experiments/multimodel-development$@/experiments/multimodel-smoke@' "$CFG" > "$SMOKE")

# CPU 准备，只消费 Development 的公开 PRE。重复执行前使用 status 核对已有合同。
for id in "${LOCAL[@]}"; do
  CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$VLLM_PY" -B -m werewolf.cli tom-llm --config "$CFG" prepare --run-id "$id" || break
done
for id in deepseek-raw openai-raw gemini-raw; do
  "$PY" -B -m werewolf.cli tom-llm --config "$CFG" prepare --run-id "$id" --request-limit 2068 || break
done
# 可独立执行，输入同一固定 30 局。只写该配置根的 epoch35。
"$PY" -B -m werewolf.cli tom-llm --config "$CFG" predict-epoch35 --temporal "$TEMPORAL" --device cpu
```

仅为缺少当前 Wire 实跑证据的本地模型执行一轮技术冒烟，已验证的运行条件从 `LOCAL_SMOKE` 中跳过。下列真实请求需要事前授权。验收核对模型身份、真实输入 Token 与 CPU 预算一致、BW100 的停止及解析状态、原始回包、完整 Seal。每次只在一张 3090 上使用一个 Run 所有的模型服务。

```bash
for id in "${LOCAL_SMOKE[@]}"; do
  CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$VLLM_PY" -B -m werewolf.cli tom-llm --config "$SMOKE" prepare --run-id "$id" --smoke || break
  "$VLLM_PY" -B -m werewolf.cli tom-llm --config "$SMOKE" run --run-id "$id" --execute-live || break
done

# 正式 Development 获批且技术验收完成后，顺序使用同一 GPU。
for id in "${LOCAL[@]}"; do
  time "$VLLM_PY" -B -m werewolf.cli tom-llm --config "$CFG" run --run-id "$id" --execute-live || break
done

# 获批后可在另一终端执行，不占用本地 GPU。其他两家的 Key 可以为空。
time "$PY" -B -m werewolf.cli tom-llm --config "$CFG" --credentials "$KEYS" run --run-id deepseek-raw --execute-live
```

独立终端用同一配置及 `status --run-id RUN_ID` 查状态。先核对已有 Journal，只有明确可继续时使用 `run --resume --execute-live`。同一 Run 的 Journal 接受一个在途请求，未知结果会阻断后续执行。各本地模型和云端使用各自的 Run 锁。当前 `max-num-seqs=1` 与串行客户端匹配，单独调大该值不会形成连续批处理。全部九组 Seal 和 Epoch 35 Seal 到齐后，再按配置声明逐组传入已记录的可信摘要执行 `report`。
## 正式 Set Independent Test

正式配置为 `/data/yuxiao/TomBaseline-data/configs/set-based-independent-test.yaml`，设置
`scope: independent_test`，并只声明 `raw-non-thinking`、`qwen3-raw`、`mistral-raw`、
`glm4-raw`、`gemma4-raw`、`hunyuan7b-raw` 六组。输出根为
`/data/yuxiao/TomBaseline-data/experiments/set-based-independent-test`。合同记录冻结
150 局、2,027 个 PRE 和每组 11,614 条存活观察者请求。原生模板、模型、解码和 GPU 沿用
Development。Test 无 Smoke 条件。

取得正式运行授权后，使用现有 `prepare`、`run --execute-live`、`status` 和
`report`。六组按同一张 GPU 串行执行。已封存的 Run 回读原 Seal。中断后先看
`status` 和所属服务状态。服务已退出并且状态为 `pending`、`not_executed` 或
`received` 时，可显式使用 `run --resume --execute-live`。原 Journal 会保留
已完成请求，已持久化但未完成解析的回包会重解析。遇到 `dispatched`、`unknown`、
损坏回包或服务归属异常，保留证据，停止派发。收到授权且确认服务归属后，可通过
`stop` 退出所属服务。GPU 释放核验继续使用原空闲条件。

六份正式 Test Seal 全部就绪后，通过 `report` 为每组提供明确的
`--sealed-run RUN_ID=DIGEST`，并绑定 `--epoch35` 到原千局 `predictions`、
`--epoch35-digest` 到 `a6e7ddecbb47f3c7798d886340a4a6f8493c9170e5f9737fee56d7bb6afb509c`。
评分先核验六 Seal、冻结评价身份与 Epoch 35 公开对齐，再读取入选游戏的监督并计算
实际 Primary、NU。正式 System KL 使用 `epsilon=1e-6`，报告同时封存 TV、固定
Top-1 NU、Tie-aware Top-1 NU、未平滑 JSD 和平滑敏感性。联合 Analysis 直接提供
`analysis.json`、`metrics.csv`、`paired.csv`、`per-game.csv`、`population.csv`。
旧 Development 报告按其原 Source 追溯。
## Distribution 补充对照

`classic7_suspicion_distribution_prediction` 是已评分同一 Test 人口上的事后补充对照。
沿用六组 Set 主实验模型、公开输入、设备及解码条件。配置复用 Set Test 的模型与数据字段，
设置 `protocol: classic7_suspicion_distribution_prediction`。建议用
`distribution-based-smoke.yaml` 与 `distribution-based-independent-test.yaml`，
各指定同名独立输出根。Smoke 设置 `scope: development` 并用
`prepare --smoke`，只发送原四个 Development 任务。正式合同设置
`scope: independent_test`，每组 11,614 条。先评审 Smoke 和合同，再单独授权正式运行。

权重 JSON Schema 和 Decimal 解析沿用 BW100。有限数值在 0 至 100 之间，生成使用
普通十进制写法。正和归一化，合法全零单列且映射 Uniform。最终报告的 `--sealed-run`
只填写六份新 Distribution Test Seal，原 Set 六份 Seal 由固定的历史 Analysis Manifest
绑定并回放。报告保留原 Epoch 35 Seal。两个协议的十二份公开预测与评价身份核验通过后，
才读取同一 150 局监督。联合表中 `distribution/<run-id>` 表示直接概率分布方法，
并输出同模型 Distribution 减 Set 的配对结果。

## DeepSeek Responses 合成 Smoke

在 Ubuntu 正式 checkout 中用 TomBaseline 专用 Python 执行以下零网络命令。
凭证仅从已有 `/data/yuxiao/TomBaseline-data/credentials/providers.env` 读取目标变量。
目录和文件须归执行用户所有，权限分别为 700 和 600，路径各级拒绝符号链接。

```bash
cd /home/dell/yuxiao/Untrusted_Network_Simulation
TOM_BASELINE_PY=/data/yuxiao/envs/untrusted-network-simulation-tom-baseline/bin/python
"$TOM_BASELINE_PY" -B -m werewolf.cli tom-llm api-smoke preflight
"$TOM_BASELINE_PY" -B -m werewolf.cli tom-llm api-smoke prepare
"$TOM_BASELINE_PY" -B -m werewolf.cli tom-llm api-smoke readback
```

输出根为 `/data/yuxiao/TomBaseline-data/experiments/deepseek-flash-api-smoke/`。
`set/` 和 `distribution/` 各绑定同一合成 PRE 的七个有序观察者及独立合同。
每组最多七次物理尝试，每个观察者一次。两个 Run 共享 1.00 USD 费用上限。
预检费用以完整 Wire 字节数及固定输入余量估算，按峰时无缓存报价；
每次派发的工程门禁还按厂商完整上下文上限预留单次峰值费用。
未知或已拒绝的派发冻结两组；已持久化回包只做离线重解析。

本入口默认只执行所选的零网络操作。后续取得独立授权后，`api-smoke run`
须显式提供 `--execute-live`，并回读已经冻结的两份合成合同。合成合同的 scope 为
`api_smoke`，正式 Independent Test 入口仍有独立门禁。真实 Schema 接受率、
合法响应率和各项 Schema 约束的服务端执行证据分别登记。
