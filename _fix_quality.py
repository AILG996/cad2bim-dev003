"""质量整改批处理：修不可编译文件（BOM / UTF-16 null 字节）+ 清绝对路径泄漏。

改动前逐项打印，改后重新 compile 校验。跑法： python _fix_quality.py
"""

import re
import sys
from pathlib import Path

# ---------- 1. 编码修复：去 BOM；UTF-16(null 字节) 转 UTF-8 ----------
BOM = b"\xef\xbb\xbf"
enc_fixed = []
for p in Path(".").glob("*.py"):
    raw = p.read_bytes()
    if not raw:
        continue
    new = raw
    if new.startswith(BOM):
        new = new[len(BOM):]
        note = "去掉 UTF-8 BOM"
    elif b"\x00" in new:  # UTF-16 保存的脚本
        for enc in ("utf-16", "utf-16-le", "utf-16-be"):
            try:
                txt = raw.decode(enc)
                break
            except Exception:  # noqa: BLE001
                continue
        else:
            print(f"SKIP {p.name}: 含 null 但无法按 UTF-16 解码")
            continue
        new = txt.replace("\ufeff", "").encode("utf-8")
        note = "UTF-16 → UTF-8"
    else:
        continue
    p.write_bytes(new)
    try:
        compile(new.decode("utf-8"), str(p), "exec")
        ok = "compile OK"
    except SyntaxError as e:
        ok = f"STILL BROKEN: {e}"
    enc_fixed.append(f"{p.name}: {note} → {ok}")

print("=== 编码修复 ===")
for line in enc_fixed:
    print("  " + line)

# ---------- 2. 绝对路径泄漏清理 ----------
REPL = [
    # 文档/默认值里的队友本机目录（Caesar 的 <repo>）换成仓库相对写法
    (re.compile(r"[dD]:\\+开发003\\+data\\+sample"), "data/sample"),
    (re.compile(r"[dD]:\\+开发003\\+artifacts\\+sample"), "artifacts/sample"),
    (re.compile(r"[dD]:\\+开发003\\+data"), "data"),
    (re.compile(r"[dD]:\\+开发003\\+artifacts"), "artifacts"),
    (re.compile(r"[dD]:\\+开发003"), "<repo>"),
    # 本轮工具脚本里暴露的本机路径
    (re.compile(r"[A-Za-z]:\\+天池赛2个\\+data\\+sample-png2svg"), "../data/sample-png2svg"),
    (re.compile(r"[A-Za-z]:\\+天池赛2个\\+repo\\+pr4_body\.md"), "../pr4_body.md"),
    (re.compile(r"[A-Za-z]:\\+天池赛2个\\+pr4_body\.md"), "../pr4_body.md"),
    (re.compile(r"[A-Za-z]:\\+天池赛2个"), "<workspace>"),
]

path_fixed = []
for p in Path(".").rglob("*"):
    if not p.is_file():
        continue
    # 只动 .py 的可执行位置；刻意不动 .md——文档里的 `<repo>` 是队友对当时本机环境的
    # 叙述（如 OPTIMIZATION_REPORT 那句"去掉硬编码 <repo> 改为仓库相对路径"），
    # 全局替换会把那句话本身改坏，语义破坏比路径泄漏更糟。
    if p.suffix.lower() != ".py":
        continue
    try:
        txt = p.read_text(encoding="utf-8")
    except Exception:  # noqa: BLE001
        continue
    orig = txt
    for rx, rep in REPL:
        txt = rx.sub(rep, txt)
    if txt != orig:
        p.write_text(txt, encoding="utf-8", newline="")
        n = sum(1 for a, b in zip(orig.splitlines(), txt.splitlines()) if a != b)
        path_fixed.append(f"{p}: 改动 {n} 行")

print("\n=== 绝对路径清理 ===")
for line in path_fixed:
    print("  " + line)

# ---------- 3. 复扫：确认不再有本机绝对路径混进 .py ----------
leftover = []
rx = re.compile(r"[A-Za-z]:\\+[^\\\s`'\"]*\\+(?:开发003|天池)")
for p in Path(".").rglob("*.py"):
    try:
        t = p.read_text(encoding="utf-8")
    except Exception:  # noqa: BLE001
        continue
    for i, line in enumerate(t.splitlines(), 1):
        if rx.search(line):
            leftover.append(f"{p}:{i} {line.strip()[:90]}")
print("\n=== 残留本机路径（.py） ===")
print("\n".join("  " + x for x in leftover[:10]) or "  (none)")
