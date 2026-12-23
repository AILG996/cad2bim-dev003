"""把本轮挖掘筛出的 4 个候选仓库拉到 research/（tarball 走 codeload，失败自动退 gh-proxy）。

跑法： python _fetch_candidates.py
"""

import io
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

REPOS = [
    "nopperl/marked-lineart-vectorization",   # Apache-2.0 线稿 encoder-decoder 矢量化
    "nickiliak/Floorplan-Diffusion-Models",   # MIT HouseDiffusion 微调（CubiCasa→矢量）
    "nniccolb/cubicasa5k-multi-task-model",   # Raster-to-Vector 适配版
    "apendua/dxf2svg",                        # 无声明★40 纯 Python，取 SVG 输出写法
]
BRANCHES = ["main", "master"]
DEST = Path(__file__).resolve().parents[0] / "research"
DEST.mkdir(exist_ok=True)


def fetch(owner_repo):
    for br in BRANCHES:
        for tmpl in ("https://codeload.github.com/{r}/tar.gz/refs/heads/{b}",
                     "https://gh-proxy.com/https://github.com/{r}/archive/refs/heads/{b}.tar.gz"):
            url = tmpl.format(r=owner_repo, b=br)
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "research-fetch"})
                data = urllib.request.urlopen(req, timeout=90).read()
                if len(data) < 2048:
                    continue
                tf = tarfile.open(fileobj=io.BytesIO(data), mode="r:gz")
                name = owner_repo.split("/")[1]
                out = DEST / name
                if out.exists():
                    print(f"{owner_repo}: 已存在，跳过")
                    return True
                tf.extractall(DEST, filter="data")
                extracted = DEST / f"{name}-{br}"
                if extracted.exists():
                    extracted.rename(out)
                print(f"{owner_repo}: OK ({br}, {len(data)//1024} KB) -> {out}")
                return True
            except Exception as e:  # noqa: BLE001
                print(f"{owner_repo}@{br} 失败: {type(e).__name__} {str(e)[:60]}")
    return False


ok = sum(1 for r in REPOS if fetch(r))
print(f"\n完成 {ok}/{len(REPOS)}")
sys.exit(0 if ok else 1)
