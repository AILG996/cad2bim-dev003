"""生成独立错例页。用临时目录复制公开输入，保留真实的正常题作为对照。"""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from cad2bim.p01 import check_pack


def demonstrate():
    root = Path(__file__).resolve().parents[1]
    sample = root / "data/sample"
    review = json.loads((root / "configs/p01_sample_review.json").read_text(encoding="utf8"))
    with TemporaryDirectory() as temp:
        for cid in ("001", "002", "003", "004"):
            target = Path(temp) / cid
            (target / "input").mkdir(parents=True)
            for rel in ("instruction.md", "input/architecture.dxf", "input/structure.dxf"):
                if cid == "001" and rel == "input/structure.dxf":
                    continue
                src_id = "001" if cid == "003" and rel == "instruction.md" else cid
                shutil.copyfile(sample / src_id / rel, target / rel)
        path = Path(temp) / "002/instruction.md"
        path.write_text(path.read_text(encoding="utf8").replace("280 毫米", "270 毫米"), encoding="utf8")
        run, report = check_pack(temp, "demo", root / "artifacts/p01", review=review)
        assert [item["case_key"] for item in report["blocked"]] == ["demo:001", "demo:002", "demo:003"]
        assert "structure.dxf" in report["blocked"][0]["errors"][0]
        assert "楼梯踏步" in report["blocked"][1]["errors"][0]
        assert "标题" in report["blocked"][2]["errors"][0]
        for item in report["cases"]:
            print(item["case_key"], *item["errors"] or ["通过"])
        print(run / "index.html")


if __name__ == "__main__":
    demonstrate()
