# -*- coding: utf-8 -*-
"""初赛/样题视图诊断：把 detect_floor_plan_views 失败原因拆到可行动粒度。

输出每题：
  A. 候选图框数（两条来源：封闭 LWPOLYLINE / 图框 INSERT）
  B. 模型空间所有含"图"的文字样本（图名候选，按字高排序）
  C. 现有 parse_floor_plan_title 命中的标题
  D. 未命中但形似图名的文字（用于补正则）
  E. 轴网图层名与线数（判断 is_grid_line_layer 是否漏配）
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import ezdxf

sys.path.insert(0, str(Path(__file__).parent / "src"))

from cad2bim.views.dxf_utils import (  # noqa: E402
    get_text_anchor_xy,
    get_text_content,
    is_grid_bubble_layer,
    is_grid_line_layer,
)
from cad2bim.views.plan_splitter import (  # noqa: E402
    _collect_candidate_frames,
    detect_floor_plan_views,
    parse_floor_plan_title,
)

TITLEISH = re.compile(r"(平面图|配筋图|结构图|剖面图|立面图|详图|大样|柱表|门窗表|说明)")
PLAN_LIKE = re.compile(r"^.{0,14}(?:层|顶|底|面)?\s*(?:建筑|结构|梁|板|柱|基础|屋面|屋顶)?\s*平面(?:布置)?图")


def dump_case(case_dir: Path) -> dict:
    out: dict = {"case": case_dir.name}
    for kind, fname in (("arch", "architecture.dxf"), ("struct", "structure.dxf")):
        p = case_dir / "input" / fname
        if not p.exists():
            out[kind] = "MISSING"
            continue
        doc = ezdxf.readfile(str(p))
        msp = doc.modelspace()

        frames = _collect_candidate_frames(msp, 15000.0, 10000.0)

        texts = []
        for ent in msp.query("TEXT MTEXT"):
            t = get_text_content(ent)
            if not t:
                continue
            x, y = get_text_anchor_xy(ent)
            try:
                if ent.dxftype() == "MTEXT":
                    h = float(ent.dxf.get("char_height", 0.0) or 0.0)
                else:
                    h = float(ent.dxf.get("height", 0.0) or 0.0)
            except Exception:  # noqa: BLE001
                h = 0.0
            texts.append({"t": t, "x": x, "y": y, "h": h, "layer": ent.dxf.layer})

        titleish = [a for a in texts if TITLEISH.search(a["t"]) and len(a["t"]) <= 24]
        hit = [a["t"] for a in titleish if parse_floor_plan_title(a["t"])]
        miss = [a["t"] for a in titleish if not parse_floor_plan_title(a["t"])]

        layers = Counter(e.dxf.layer for e in msp if e.dxftype() in ("LINE", "LWPOLYLINE"))
        grid_layers = {
            ly: n for ly, n in layers.items() if is_grid_line_layer(ly) or is_grid_bubble_layer(ly)
        }
        # 轴网易漏配：线型名含轴/GRID 但被判定排除的
        cand_axis_layers = {ly: n for ly, n in layers.items() if re.search(r"轴|GRID|AXIS|DOTE|CENTER|点划", ly, re.I)}

        views = detect_floor_plan_views(doc, discipline="arch" if kind == "arch" else "struct")
        h = doc.header
        out[kind] = {
            "insunits": h.get("$INSUNITS"),
            "acadver": h.get("$ACADVER"),
            "frames": len(frames),
            "texts": len(texts),
            "titleish": len(titleish),
            "title_hit": sorted(set(hit))[:12],
            "title_miss_top": [x["t"] for x in sorted(set_map(miss), key=lambda a: -a["h"])][:25]
            if False
            else sorted(set(miss))[:25],
            "grid_layers": dict(grid_layers),
            "axis_like_layers": dict(cand_axis_layers),
            "views_detected": [v["view_id"] for v in views],
            "views_n": len(views),
        }
    return out


def set_map(items):
    return items


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/preliminary")
    report = {}
    for case in sorted(p for p in root.iterdir() if p.is_dir()):
        try:
            report[case.name] = dump_case(case)
        except Exception as exc:  # noqa: BLE001
            import traceback

            report[case.name] = {"error": repr(exc), "tb": traceback.format_exc()}
            print(traceback.format_exc())
        v = report[case.name]
        a = v.get("arch", {})
        s = v.get("struct", {})
        print(
            f"[{case.name}] arch: frames={a.get('frames')} titleish={a.get('titleish')} "
            f"hit={len(a.get('title_hit', []))} views={a.get('views_n')} | "
            f"struct: frames={s.get('frames')} views={s.get('views_n')}"
        )
        if a.get("title_miss_top"):
            print(f"      MISS样本: {a['title_miss_top'][:8]}")
    Path("prelim_diag.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf8")
    print("\n-> prelim_diag.json")


if __name__ == "__main__":
    main()
