"""将验收结果打包成单文件，浏览器不请求任何外部资源。"""

import json
import os
from pathlib import Path
import subprocess
import sys


def build(root):
    here = Path(__file__).resolve().parent
    out = root / "evaluation"
    build_dir = Path(os.environ["THREE_BUILD"])
    modules = build_dir / "node_modules"
    bundle = build_dir / "codex-acceptance.min.js"
    subprocess.run(
        [
            "node",
            str(modules / "esbuild/bin/esbuild"),
            str(here / "view.js"),
            "--bundle",
            "--minify",
            "--format=iife",
            "--legal-comments=none",
            "--outfile=" + str(bundle),
        ],
        env=dict(os.environ, NODE_PATH=str(modules)),
        check=True,
    )
    html = (here / "template.html").read_text("utf8")
    data = {
        k: json.loads((out / (k + ".json")).read_text("utf8"))
        for k in ("codex", "answer", "report")
    }
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    html = html.replace("/*LICENSE*/", (modules / "three/LICENSE").read_text("utf8"))
    html = html.replace("/*CODE*/", bundle.read_text("utf8")).replace(
        "/*DATA*/", payload
    )
    (out / "index.html").write_text(html, "utf8")
    print(out / "index.html")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
