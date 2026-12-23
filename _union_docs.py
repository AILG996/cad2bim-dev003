"""用 UTF-8 字节安全地做三方 union 合并，修掉刚才 PowerShell 重定向写成 UTF-16 导致的
"Cannot merge binary files"（那三个文档当时实际退化成 ours，main 侧追加丢了）。

处理 3 个 markdown + 1 个导航 html；html 额外校验结构是否被 union 复制出双份标签。
"""

import subprocess
import sys
import tempfile
import os

FILES = ["PROGRESS.md", "README.md", "docs/ARCHITECTURE.md", "开发003_任务导航.html"]


REV_BASE, REV_OURS, REV_THEIRS = "d7faa79", "2f29a62", "8ae12e6"


def blob(rev, path):
    r = subprocess.run(["git", "show", f"{rev}:{path}"], capture_output=True)
    if r.returncode != 0:
        return None
    return r.stdout


for f in FILES:
    b, o, t = blob(REV_BASE, f), blob(REV_OURS, f), blob(REV_THEIRS, f)
    if o is None or t is None:
        print(f"{f}: 有一侧不存在该文件 → 交人工处理，跳过")
        continue
    if b is None:
        print(f"{f}: 无共同祖先版本（add/add）→ union 仍可做，base 用空")
        b = b""

    with tempfile.NamedTemporaryFile("wb", suffix=".base", delete=False) as fb, \
         tempfile.NamedTemporaryFile("wb", suffix=".ours", delete=False) as fo, \
         tempfile.NamedTemporaryFile("wb", suffix=".theirs", delete=False) as ft:
        fb.write(b); fo.write(o); ft.write(t)
        bp, op, tp = fb.name, fo.name, ft.name

    r = subprocess.run(["git", "merge-file", "--union", "-p", op, bp, tp], capture_output=True)
    merged = r.stdout if r.returncode >= 0 else o
    for p in (bp, op, tp):
        os.unlink(p)

    # markdown：允许 union 直接落地；html：校验结构没被复制成双份
    tag = "<html"
    low = merged.decode("utf-8", "replace").lower()
    if f.endswith(".html") and low.count(tag) > 1:
        print(f"{f}: union 后 <html> 出现 {low.count(tag)} 次 → 改用 ours 并把 theirs 独有段落到末尾注释区")
        ours_txt = o.decode("utf-8", "replace")
        extra = t.decode("utf-8", "replace")
        marker = "<!-- main 侧独有内容（自动并入，人工复核可删） -->"
        merged = (ours_txt.replace("</body>", f"{marker}\n{extra}\n</body>")
                  if "</body>" in ours_txt else ours_txt + "\n" + marker + "\n" + extra)

    open(f, "wb").write(merged if isinstance(merged, bytes) else merged.encode("utf-8"))
    subprocess.run(["git", "add", "--", f], check=True)
    n_ours = len(o.splitlines())
    n_theirs = len(t.splitlines())
    print(f"{f}: union 写入 {len(merged.splitlines())} 行（ours {n_ours} / theirs {n_theirs}）")

print("\n剩余未解决冲突:")
left = subprocess.run(["git", "diff", "--name-only", "--diff-filter=U"], capture_output=True, text=True).stdout.strip()
print(left or "(none)")
