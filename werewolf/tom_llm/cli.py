"""唯一的 uns tom-llm 命令入口。"""

from werewolf.tom_llm.prompt import CONDITIONS


def register(commands):
    root = commands.add_parser("tom-llm", help="固定 Development 人口的 BW100 Baseline")
    root.add_argument("--config", default="tom-llm.yaml")
    sub = root.add_subparsers(dest="operation", required=True)
    for name in ("prepare", "run", "status", "stop"):
        p = sub.add_parser(name)
        p.add_argument("--run-id", required=True, choices=CONDITIONS)
        if name == "prepare":
            p.add_argument("--smoke", action="store_true", help="选择独立的 Raw Thinking 公开冒烟请求")
        if name in ("run", "stop"):
            p.add_argument("--execute-live", action="store_true")
        if name == "run":
            p.add_argument("--resume", action="store_true")
    p = sub.add_parser("predict-epoch35", help="封存固定 Development 人口的 Epoch 35 公开预测")
    p.add_argument("--temporal", required=True)
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    p = sub.add_parser("report")
    p.add_argument("--sealed-run", action="append", required=True, help="运行名=可信 Seal 摘要，三组各一份")
    p.add_argument("--epoch35", required=True, help="Epoch 35 Development 预测资产路径")
    p.add_argument("--epoch35-digest", required=True, help="可信 Epoch 35 Development Seal 摘要")
    p.add_argument("--output", required=True)
