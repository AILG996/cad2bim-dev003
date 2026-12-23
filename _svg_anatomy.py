"""解剖 PNG2SVG 参考 SVG：元素类型、transform 用法、语义类别分布、坐标写法。

目的：判定"合规适配器"的工作量（赛题只允许 line/path/circle/text，几何禁用 transform）。
跑法： python _svg_anatomy.py D:\天池赛2个\data\sample-png2svg 001 006
"""

import collections
import re
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else r"D:\天池赛2个\data\sample-png2svg")
cases = sys.argv[2:] or ["001", "006"]

ATTR = re.compile(r'([a-zA-Z:-]+)\s*=\s*"([^"]*)"')

for c in cases:
    f = root / c / "reference.svg"
    if not f.exists():
        print(c, "missing", f)
        continue
    s = f.read_text(encoding="utf-8", errors="replace")
    tags = collections.Counter(re.findall(r"<([A-Za-z][\w-]*)", s))
    sem = collections.Counter(re.findall(r'data-semantic-name="([^"]+)"', s))
    vb = re.search(r'viewBox="([^"]+)"', s)
    wh = re.search(r'width="([^"]+)"', s)
    tr_elems = re.findall(r"<(\w+)[^>]*\stransform=", s)
    px = len(re.findall(r'="[\d.]+px"', s))
    styles = collections.Counter(re.findall(r'style="([^"]{0,40})', s))
    print("=" * 70)
    print(f"{c}: bytes={len(s)}  viewBox={vb.group(1) if vb else '?'}  width={wh.group(1) if wh else '?'}")
    print(f"  element tags: {dict(tags.most_common(12))}")
    print(f"  transform on: {dict(collections.Counter(tr_elems).most_common(6))}  (共 {len(tr_elems)} 处)")
    print(f"  带 px 后缀的属性数: {px}")
    print(f"  语义标注元素: {sum(sem.values())} 个，类别 {len(sem)} 种")
    print(f"  top classes: {dict(sem.most_common(12))}")
    print(f"  rare classes: {dict(sorted(sem.items(), key=lambda kv: kv[1])[:8])}")
    if styles:
        print(f"  style 值样例: {dict(styles.most_common(3))}")
