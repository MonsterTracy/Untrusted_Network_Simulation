"""唯一的 uns tom-llm 命令入口。"""

def register(commands):
    root = commands.add_parser("tom-llm", help="固定 Development 人口的 ToM Baseline")
    root.add_argument("--config", default="tom-llm.yaml")
    root.add_argument("--credentials", help="仅云端查询或生成读取的私有凭证文件")
    sub = root.add_subparsers(dest="operation", required=True)
    smoke = sub.add_parser("api-smoke", help="独立 DeepSeek 合成 Smoke 的零网络预检、合同准备和回读")
    smoke.add_argument("smoke_action", choices=("preflight", "prepare", "readback"))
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
    p = sub.add_parser("predict-epoch35", help="封存固定 Development 人口的 Epoch 35 公开预测")
    p.add_argument("--temporal", required=True)
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p = sub.add_parser("report")
    p.add_argument("--sealed-run", action="append", required=True, help="为配置声明的每组提供运行名=可信 Seal 摘要")
    p.add_argument("--epoch35", required=True, help="Epoch 35 Development 预测资产路径")
    p.add_argument("--epoch35-digest", required=True, help="可信 Epoch 35 Development Seal 摘要")
    p.add_argument("--output", required=True)
