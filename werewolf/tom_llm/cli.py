"""唯一的 uns tom-llm 命令入口。"""

from werewolf.tom_llm.prompt import HISTORIES, OUTPUTS


def register(commands):
    root = commands.add_parser("tom-llm", help="从固定 Validation 准备、运行和评分 ToM Baseline")
    root.add_argument("--config", default="tom-llm.yaml")
    sub = root.add_subparsers(dest="operation", required=True)
    for name in ("prepare", "run", "status", "stop"):
        p = sub.add_parser(name)
        p.add_argument("--run-id", required=True)
        if name == "prepare":
            p.add_argument("--history", required=True, choices=HISTORIES)
            p.add_argument("--output-protocol", required=True, choices=OUTPUTS)
        if name in ("run", "stop"):
            p.add_argument("--execute-live", action="store_true")
        if name == "run":
            p.add_argument("--resume", action="store_true")
    p = sub.add_parser("report")
    p.add_argument("--sealed-run", action="append", required=True, help="Run ID=可信结果 Seal 摘要，四组各一份")
    p.add_argument("--output", required=True)
