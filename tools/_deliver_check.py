# -*- coding: utf-8 -*-
"""R273 交付健全性：prelim_v3 20 SVG 结构检查 + 提交包命名干跑（不写 zip 到仓库外, 不上传）。"""
import os, re, sys, glob
import xml.etree.ElementTree as ET

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT)

print("== 1) prelim_v3 SVG 结构 ==")
bad = 0
for p in sorted(glob.glob("artifacts/png2svg_prelim_v3/*.svg")):
    q = os.path.basename(p)
    s = open(p, encoding="utf-8").read()
    issues = []
    try:
        root = ET.fromstring(s)
    except ET.ParseError as e:
        issues.append("XML:%s" % e)
        root = None
    if root is not None:
        vb = root.get("viewBox") or ""
        parts = vb.split()
        if len(parts) != 4:
            issues.append("viewBox=%r" % vb)
        n_el = 0
        for el in root.iter():
            tag = el.tag.split("}")[-1]
            if tag in ("svg", "g"):
                continue
            n_el += 1
            # 参考件口径: text 元素本来就无 data-semantic-name(ref_001 49/49 实证),
            # 只 line/path/circle 要求带类。检查器按此对齐, 避免误报 20/20。
            if tag != "text" and not el.get("data-semantic-name"):
                issues.append("missing-cls@%s" % tag)
                break
            for k, v in el.attrib.items():
                if k in ("x1", "y1", "x2", "y2", "cx", "cy", "r", "width", "height", "font-size"):
                    try:
                        f = float(v)
                        if not (-1e7 < f < 1e7) or f != f:
                            issues.append("badnum %s=%s" % (k, v))
                            break
                    except ValueError:
                        pass
        if n_el == 0:
            issues.append("empty")
    if issues:
        bad += 1
        print("  %s BAD: %s" % (q, issues[:3]))
print("  结构异常文件=%d/20" % bad)

print("== 2) CAD prelim_v6 时效 ==")
import subprocess
import datetime as _dt
try:
    d = subprocess.run(["git", "log", "-1", "--format=%h %ad %s", "--date=iso", "--", "src/"],
                       capture_output=True).stdout.decode("utf-8", "replace").strip()
except Exception as e:  # noqa: BLE001
    d = "ERR %r" % e
print("  最近 src 提交:", d[:90])
ts = os.path.getmtime("artifacts/prelim_v6/001/001.ifc")
print("  prelim_v6/001.ifc mtime:", _dt.datetime.fromtimestamp(ts).isoformat())

print("== 3) 提交包命名干跑 ==")
cad_missing = [q for q in ["%03d" % i for i in range(1, 11)]
               if not os.path.isfile("artifacts/prelim_v6/%s/%s.ifc" % (q, q))]
png_missing = [q for q in ["%03d" % i for i in range(1, 21)]
               if not os.path.isfile("artifacts/png2svg_prelim_v3/%s.svg" % q)]
print("  CAD ifc 缺失:", cad_missing or "无(10/10)")
print("  PNG svg 缺失:", png_missing or "无(20/20)")
