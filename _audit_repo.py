"""仓库合规与质量审计：一次扫完个人信息、路径泄漏、密钥、硬编码题号、调试残留、语法可编译性。

只读，输出问题清单（不自动改）。跑法： python _audit_repo.py [--json]
"""

import json
import re
import subprocess
import sys
from pathlib import Path

# ---- 待查项（类别 -> 编译好的正则）----
PATTERNS = {
    # 个人身份信息：真实手机号 / QQ 邮箱 / 11 位手机号形态
    "PII_手机号或QQ": re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)|(?<!\d)\d{9,11}@qq\.com"),
    "PII_第三方邮箱署名": re.compile(r"[A-Za-z0-9._%+-]+@(?:qq|163|126|gmail|outlook)\.com"),
    "本机绝对路径": re.compile(r"[A-Za-z]:\\\\?(?:Users|天池|开发003|ProgramData)|/home/[a-z0-9_]{3,}"),
    "密钥令牌": re.compile(r"ghp_[A-Za-z0-9]{20}|github_pat_[A-Za-z0-9]{20}|sk-[A-Za-z0-9]{16,}|-----BEGIN [A-Z ]*PRIVATE KEY"),
    "硬编码题号": re.compile(r"""['"]0(?:0[1-9]|10)['"]"""),
    "调试残留": re.compile(r"^\s*(?:import\s+pdb|pdb\.set_trace\(\)|breakpoint\(\))|TODO|FIXME|XXX|HACK"),
    "吞异常": re.compile(r"except\s+Exception\s*:\s*pass"),
    "裸except": re.compile(r"except\s*:"),
}

# 题号字面量在诊断/工具脚本里是合法用法，只有生产链路 src/ 才算风险
SRC_STRICT = {"硬编码题号"}
SKIP_EXT = {".dxf", ".ifc", ".zip", ".png", ".pdf", ".lock", ".blend"}

files = subprocess.run(["git", "ls-files"], capture_output=True, text=True, encoding="utf-8").stdout.splitlines()
print(f"tracked files = {len(files)}")

hits = {}
per_file_stats = {}
syntax_fail = []

for f in files:
    p = Path(f)
    if not p.exists() or p.suffix.lower() in SKIP_EXT:
        continue
    try:
        txt = p.read_text(encoding="utf-8", errors="strict")
    except Exception:  # noqa: BLE001
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:  # noqa: BLE001
            continue
    if p.suffix == ".py":
        try:
            compile(txt, f, "exec")
        except SyntaxError as e:
            syntax_fail.append(f"{f}: {e}")
    in_src = f.startswith("src/")
    per_file_stats[f] = len(txt.splitlines())
    for cat, rx in PATTERNS.items():
        for m in rx.finditer(txt):
            if cat in SRC_STRICT and not in_src:
                continue
            line_no = txt.count("\n", 0, m.start()) + 1
            snippet = txt.splitlines()[line_no - 1].strip()[:110]
            hits.setdefault(cat, []).append((f, line_no, snippet))

print("\n" + "=" * 72)
print("审计结果")
print("=" * 72)
print(f"Python 语法不可编译: {len(syntax_fail)}")
for s in syntax_fail:
    print("   ", s)

order = ["密钥令牌", "PII_手机号或QQ", "PII_第三方邮箱署名", "本机绝对路径", "硬编码题号", "裸except", "吞异常", "调试残留"]
for cat in order:
    items = hits.get(cat, [])
    print(f"\n[{cat}] 命中 {len(items)}")
    seen = set()
    shown = 0
    for f, ln, sn in items:
        key = f
        if key in seen and shown > 12:
            continue
        seen.add(key)
        print(f"    {f}:{ln}  {sn}")
        shown += 1
        if shown >= 16:
            print("    ...（同类截断）")
            break

if "--json" in sys.argv:
    Path("_audit.json").write_text(json.dumps({"hits": hits, "syntax_fail": syntax_fail}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n_json -> _audit.json")
