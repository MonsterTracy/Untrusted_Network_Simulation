"""唯一的 uns tom-llm 命令入口。"""

def register(commands):
    root = commands.add_parser("tom-llm", help="固定 Development 人口的 ToM Baseline")
    root.add_argument("--config", default="tom-llm.yaml")
    root.add_argument("--credentials", help="仅云端查询或生成读取的私有凭证文件")
    sub = root.add_subparsers(dest="operation", required=True)
    smoke = sub.add_parser("api-smoke", help="独立 DeepSeek 合成 Smoke")
    smoke_actions = smoke.add_subparsers(dest="smoke_action", required=True)
    for action in ("preflight", "prepare", "readback"):
        smoke_actions.add_parser(action)
    dispatch_smoke = smoke_actions.add_parser("run", help="仅在另行获批后显式派发合成请求")
    dispatch_smoke.add_argument("--execute-live", action="store_true")
    dispatch_smoke.add_argument("--resume", action="store_true")
    for name in ("prepare", "run", "status", "stop", "metadata"):
        p = sub.add_parser(name)
        p.add_argument("--run-id", required=True)
        if name == "prepare":
            p.add_argument("--smoke", action="store_true", help="选择独立的公开冒烟请求")
            p.add_argument("--request-limit", type=int, help="云端请求数上限，整组 Development 必须显式设置")
            p.add_argument("--physical-attempt-limit", type=int, help="DeepSeek Responses 物理尝试上限，含传输重试")
        if name in ("run", "stop"):
            p.add_argument("--execute-live", action="store_true")
        if name == "run":
            p.add_argument("--resume", action="store_true")
            p.add_argument("--max-fee-usd", help="DeepSeek Responses 正式运行的已批准费用硬上限")
            p.add_argument("--replacement-authorization", help="独立 DeepSeek 续跑授权的 Manifest 摘要")
    p = sub.add_parser("predict-epoch35", help="封存固定 Development 人口的 Epoch 35 公开预测")
    p.add_argument("--temporal", required=True)
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p = sub.add_parser("report")
    p.add_argument("--sealed-run", action="append", required=True, help="为配置声明的每组提供运行名=可信 Seal 摘要")
    p.add_argument("--epoch35", required=True, help="Epoch 35 Development 预测资产路径")
    p.add_argument("--epoch35-digest", required=True, help="可信 Epoch 35 Development Seal 摘要")
    p.add_argument("--thinking-set-config", help="Thinking Set 正式配置")
    p.add_argument("--thinking-distribution-config", help="Thinking Distribution 正式配置")
    p.add_argument("--base-analysis", help="已封存的 16 方法 Analysis")
    p.add_argument("--base-analysis-digest", help="可信 16 方法 Analysis 摘要")
    p.add_argument("--output", required=True)
