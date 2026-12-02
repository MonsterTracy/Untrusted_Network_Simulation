# ToM Baseline 开发实验

当前 `uns tom-llm` 在 Epoch 35 Checkpoint 绑定的 300 局 Validation 中选择 30 局。对游戏 ID 使用固定种子 1729 和合同标识做哈希排序，再按游戏 ID 输出。每种条件对所有入选游戏的合法公开发言 PRE 和存活观察者生成请求。四种条件共用 Qwen3.5-9B Revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` 和 Non-thinking 解码。

Raw 保留已发生的公开发言正文。Structured 保留同一发言的封存 V1 动作，空动作发言仍有事件。两个条件共享公开阶段、投票、死亡与放逐、观察者、存活席和当前 PRE。公开 Run 合同只含模型执行元数据和公开任务。离线评分在四份结果 Seal 及完整公开任务核对完毕后读取原始嫌疑报告和角色。

独立 Test 的 Reference 读取复用 [Independent Test 的 Seal 读验](../../werewolf/tom/final_evaluation.py)，以冻结 Prediction Seal `a6e7ddecbb47f3c7798d886340a4a6f8493c9170e5f9737fee56d7bb6afb509c` 为可信锚点。正式候选规则为种子 1730 抽取 150 个完整游戏。当前 CLI 只开放 Development。旧 1,500 局、V1/V2、OOF Reference 和旧配对报告按各自的冻结 Source 追溯。

## CPU 全量准备

需要已同步并提交的 Source，以及已存在的 Canonical Collection、Split、Epoch 35 Checkpoint 清单、Qwen3.5-9B 和 vLLM 0.27.0 环境。确认 [配置示例](../../configs/paper/tom-llm-operations.example.yaml) 中的实际路径与选定 GPU UUID，使用源码树外的配置文件。CPU 阶段不加载权重。使用原生 Chat Template 和 Tokenizer 逐条核验完整输入，最多 7,680 个输入 token，加 512 个输出 token。任一请求超限会阻止该条件创建 Run 合同。

```bash
set -e
for history in structured raw; do
  for protocol in probability weight; do
    uns tom-llm --config "$CONFIG" prepare --run-id "$history-$protocol" \
      --history "$history" --output-protocol "$protocol"
  done
done
```

每个新 Run 的 `contract/` 下保存 `record.json` 和 `requests.jsonl`。生产准备须四个预算均通过。执行时，服务报告的实际输入 token 数还须与预算逐条一致。真实原生模板、xgrammar 两类数值 Schema 和实际服务仍需在授权后核验。

## 执行与恢复

真实执行须另获 GPU 授权。四组逐一运行，每组复用本组持有的一次 vLLM 服务实例。同一张 GPU 通过共用锁及启动检查约束。服务结束仅操作该 Run 持有的进程。

```bash
uns tom-llm --config "$CONFIG" run --run-id structured-probability --execute-live
uns tom-llm --config "$CONFIG" status --run-id structured-probability
```

依次为其他三个准备好的 Run ID 执行同样的运行命令。保留每个完成 Run 返回的 `seal/` 摘要。响应及失败证据保留于 Run 的追加式 `requests.jsonl`，有效与无效解析结果均进入完整 Seal。收到响应后中断时可重解析；尚未发送或证实未执行的请求可显式续接。通信结果未知会阻止自动重发和完整 Seal。

```bash
uns tom-llm --config "$CONFIG" stop --run-id structured-probability --execute-live
uns tom-llm --config "$CONFIG" run --run-id structured-probability --resume --execute-live
```

## 配对评分

```bash
uns tom-llm --config "$CONFIG" report \
  --sealed-run "structured-probability=$STRUCTURED_PROBABILITY_SEAL" \
  --sealed-run "raw-probability=$RAW_PROBABILITY_SEAL" \
  --sealed-run "structured-weight=$STRUCTURED_WEIGHT_SEAL" \
  --sealed-run "raw-weight=$RAW_WEIGHT_SEAL" \
  --output "$RUN_ROOT/analysis"
```

`RUN_ROOT` 为配置的 `output_root`。分析目标须为新路径。输出保留全人口、各组合法子集和共同合法交集。系统级评分仅对收到的无效响应使用 Uniform；记录中的模型预测仍为无效，原始响应完整保留。同一比较的各分布统一与六席 Uniform 混合 epsilon 1e-6。Primary 为成功报告的存活好人观察者，NU 为其中目标支持 1–5 席。使用游戏宏平均 KL、TV、Top-1_NU，游戏簇级 Bootstrap 10,000 次，种子 1729，95% 点态区间。Development 报告使用 Uniform 对照。Epoch 35 的 Development 前向须另行确定。
