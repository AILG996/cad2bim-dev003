"""仅用 Codex 已有定位批次重跑样题 001 的围护合并，先封存模型再独立验收。"""

import sys
import hashlib
import json
from pathlib import Path
from datetime import datetime


def guard(event, args):
    if event == "open" and isinstance(args[0], (str, bytes)):
        name = str(args[0]).lower().replace(chr(92), "/")
        if any(
            k in name
            for k in (
                "reference.ifc",
                "/showcase/",
                "showcase/",
                "反重力工作成品区",
                "isolated_v01",
                "pipeline_v01",
                "batch_v01",
                "/cad2bim/eval/",
            )
        ):
            raise PermissionError("生成阶段禁止访问 " + name)


def main():
    from cad2bim import p11, p14, p15, p16, p17, p18, p19, p20

    start = Path("artifacts/p07/sample/20261221-131153-721764/report.json").resolve()
    root = Path("artifacts/codex_acceptance") / datetime.now().strftime(
        "%Y%m%d-%H%M%S-%f"
    )
    root.mkdir(parents=True)
    chain = {"P07": str(start.parent)}
    current = start
    print(root, flush=True)
    for module in (p11, p14, p15, p16, p17, p18, p19, p20):
        step = module.__name__.split(".")[-1].upper()
        current, status = module.process(current, root=root)
        if not status["ok"]:
            raise ValueError(step + " 未放行")
        chain[step] = str(current)
        print(step, current.name, flush=True)
    model = Path(chain["P19"]) / "model.json"
    manifest = dict(
        chain=chain,
        sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        case_key="sample:001",
        components=len(json.loads(model.read_text("utf8"))["components"]),
    )
    (root / "frozen.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), "utf8"
    )
    print("封存", manifest["components"], manifest["sha256"])


if __name__ in ("__main__", "__mp_main__"):
    sys.addaudithook(guard)
if __name__ == "__main__":
    main()
