# -*- coding: utf-8 -*-
"""
题目说明（instruction.md）通用解析器（v0.1 最小版）。

职责：
1. 逐行读取 instruction.md，结构化提取图纸单位、允许的 IFC 版本、基准原点轴号、
   正 X/Y 轴方向、参考轴距与可选楼层完成面标高表；
2. 每个提取字段都保留 source_line（原文行号）与 raw_text（原文摘录），方便溯源核查；
3. 严禁硬编码具体题号答案，严禁在缺失必填项时静默猜测。
"""

from __future__ import annotations

import re
from pathlib import Path

from cad2bim.defaults import SPEC_UNIT_TO_MM_MAP
from cad2bim.exceptions import SpecValidationError

# 楼层名称到标准视图 ID 的通用映射
STOREY_NAME_TO_ID = {
    "首层": "F1",
    "一层": "F1",
    "二层": "F2",
    "三层": "F3",
    "四层": "F4",
    "五层": "F5",
    "六层": "F6",
    "七层": "F7",
    "八层": "F8",
    "九层": "F9",
    "十层": "F10",
    "闷顶层": "ATTIC",
    "屋顶层": "RF",
    "屋面层": "RF",
}


def _to_mm(value_str: str, unit_str: str) -> float:
    """将带单位的数值字符串（毫米/米）换算为毫米。"""
    val = float(value_str)
    if unit_str in ("毫米", "mm"):
        return val
    if unit_str in ("米", "m"):
        return val * 1000.0
    raise SpecValidationError(f"无法识别的长度单位：{unit_str}")


def parse_instruction(instruction_path: str | Path) -> dict:
    """
    解析题目目录中的 `instruction.md`。

    参数：
        instruction_path: instruction.md 文件路径。

    返回：
        结构化题规字典（长度统一为毫米，附原文行号来源）。
    """
    path = Path(instruction_path).resolve()
    if not path.exists() or path.stat().st_size == 0:
        raise SpecValidationError(f"题目说明缺失或为空：{path}")

    raw_text = path.read_text(encoding="utf-8")
    lines = raw_text.splitlines()

    unit_info: dict | None = None
    allowed_schemas: list[str] = []
    origin_info: dict | None = None
    pos_x_info: dict | None = None
    pos_y_info: dict | None = None
    axis_spacings: list[dict] = []
    elevations: list[dict] = []
    axis_equivalences: list[dict] = []
    warnings: list[str] = []

    for idx, line in enumerate(lines, start=1):
        s = line.strip()
        if not s:
            continue

        # 1. 允许的 IFC 版本
        if not allowed_schemas and "IFC2X3" in s and "IFC4" in s:
            allowed_schemas = ["IFC2X3", "IFC4"]

        # 2. 图纸单位声明（如“图纸单位为毫米。”）
        if unit_info is None:
            # 公开样题写“图纸单位为毫米”；初赛题写“输入 DXF 按 1:1 绘制，单位为毫米”。
            m_unit = re.search(
                r"(?:图纸|输入\s*DXF|DXF|1:1)[^。；\n]{0,40}?单位为\s*(毫米|米|厘米|mm|m|cm)", s
            ) or re.search(r"(?:图纸单位|单位)\s*[:：]\s*(毫米|米|厘米|mm|m|cm)", s)
            if m_unit:
                token = m_unit.group(1)
                norm = {"毫米": "mm", "米": "m", "厘米": "cm"}.get(token, token)
                unit_info = {
                    "unit": norm,
                    "factor_to_mm": SPEC_UNIT_TO_MM_MAP[norm],
                    "source_line": idx,
                    "raw_text": s,
                }

        # 3. 原点轴交点定义（如“以首层建筑平面 1 轴与 A 轴的交点为平面原点”，兼容 1/01、D-1、2-1）
        if origin_info is None:
            m_orig = re.search(
                r"以([^，。；]*?)([0-9A-Za-z][0-9A-Za-z/\-]*)\s*轴与\s*([0-9A-Za-z][0-9A-Za-z/\-]*)\s*轴的交点为平面原点",
                s,
            )
            if m_orig:
                origin_info = {
                    "storey_hint": m_orig.group(1).strip(),
                    "axis_a": m_orig.group(2).strip(),
                    "axis_b": m_orig.group(3).strip(),
                    "source_line": idx,
                    "raw_text": s,
                }
        # 3b. 可选的跨基准层原点偏移（如初赛 005：“即首层建筑平面 1 轴与 A 轴交点坐标为 (0, 10.000) 米”）
        m_ref_off = re.search(
            r"即\s*([^，。；]*?)([0-9A-Za-z][0-9A-Za-z/\-]*)\s*轴与\s*([0-9A-Za-z][0-9A-Za-z/\-]*)\s*轴交点坐标为\s*"
            r"[(（]\s*(-?\d+(?:\.\d+)?)\s*[,，]\s*(-?\d+(?:\.\d+)?)\s*[)）]\s*(毫米|米|mm|m)",
            s,
        )
        if m_ref_off and origin_info is not None:
            origin_info["ref_storey_offset"] = {
                "storey_hint": m_ref_off.group(1).strip(),
                "axis_a": m_ref_off.group(2).strip(),
                "axis_b": m_ref_off.group(3).strip(),
                "offset_xy_mm": [
                    round(_to_mm(m_ref_off.group(4), m_ref_off.group(6)), 3),
                    round(_to_mm(m_ref_off.group(5), m_ref_off.group(6)), 3),
                ],
                "source_line": idx,
            }
        # 3c. 可选的跨基准层正 X/Y 轴方向及间距（如“（首层由 1 轴指向 2 轴），两轴间距 3.600 米”“（...；首层由 A 轴指向 B 轴，两轴间距 8.100 米）”）
        if origin_info is not None and "ref_storey_offset" in origin_info:
            ro = origin_info["ref_storey_offset"]
            _m_py_cur = re.search(
                r"正\s*Y\s*由\s*([0-9A-Za-z][0-9A-Za-z/\-]*)\s*轴指向\s*([0-9A-Za-z][0-9A-Za-z/\-]*)\s*轴",
                s,
            )
            for m_sec in re.finditer(
                r"首层由\s*([0-9A-Za-z][0-9A-Za-z/\-]*)\s*轴指向\s*([0-9A-Za-z][0-9A-Za-z/\-]*)\s*轴"
                r"(?:[）)]?\s*[,，；;]?\s*两轴间距\s*([0-9]+(?:\.[0-9]+)?)\s*(毫米|米|mm|m))?",
                s,
            ):
                fa, ta = m_sec.group(1).strip(), m_sec.group(2).strip()
                if fa == ro["axis_a"]:
                    ro.setdefault("pos_x_axes", [fa, ta])
                elif fa == ro["axis_b"]:
                    ro.setdefault("pos_y_axes", [fa, ta])
                elif _m_py_cur is not None and m_sec.start() > _m_py_cur.start():
                    ro.setdefault("pos_y_axes", [fa, ta])
                else:
                    ro.setdefault("pos_x_axes", [fa, ta])
                if m_sec.group(3) and m_sec.group(4):
                    ro.setdefault("spacings_mm", []).append({
                        "from_axis": fa,
                        "to_axis": ta,
                        "distance_mm": round(_to_mm(m_sec.group(3), m_sec.group(4)), 3),
                        "source_line": idx,
                    })

        # 4. 正 X / 正 Y 方向（如“正 X 由 1 轴指向 3 轴，正 Y 由 A 轴指向 F 轴”）
        m_px = re.search(r"正\s*X\s*由\s*([0-9A-Za-z][0-9A-Za-z/\-]*)\s*轴指向\s*([0-9A-Za-z][0-9A-Za-z/\-]*)\s*轴", s)
        if m_px and pos_x_info is None:
            pos_x_info = {
                "from_axis": m_px.group(1).strip(),
                "to_axis": m_px.group(2).strip(),
                "source_line": idx,
                "raw_text": s,
            }

        m_py = re.search(r"正\s*Y\s*由\s*([0-9A-Za-z][0-9A-Za-z/\-]*)\s*轴指向\s*([0-9A-Za-z][0-9A-Za-z/\-]*)\s*轴", s)
        if m_py and pos_y_info is None:
            pos_y_info = {
                "from_axis": m_py.group(1).strip(),
                "to_axis": m_py.group(2).strip(),
                "source_line": idx,
                "raw_text": s,
            }

        # 5. 参考轴距（用于自动对齐后的独立误差复核）
        for m_sp in re.finditer(
            r"([0-9A-Za-z][0-9A-Za-z/\-]*)\s*轴?至\s*([0-9A-Za-z][0-9A-Za-z/\-]*)\s*轴间距\s*([0-9]+(?:\.[0-9]+)?)\s*(毫米|米|mm|m)",
            s,
        ):
            axis_spacings.append({
                "from_axis": m_sp.group(1),
                "to_axis": m_sp.group(2),
                "distance_mm": round(_to_mm(m_sp.group(3), m_sp.group(4)), 3),
                "source_line": idx,
            })
        # 兼容“正 X 由 1 轴指向 2 轴，两轴间距 9.000 米。”
        if m_px:
            m_pair_x = re.search(r"两轴间距\s*([0-9]+(?:\.[0-9]+)?)\s*(毫米|米|mm|m)", s[m_px.end():])
            if m_pair_x and (m_py is None or s[m_px.end():m_px.end() + m_pair_x.start()].find("正") == -1):
                axis_spacings.append({
                    "from_axis": m_px.group(1),
                    "to_axis": m_px.group(2),
                    "distance_mm": round(_to_mm(m_pair_x.group(1), m_pair_x.group(2)), 3),
                    "source_line": idx,
                })
        if m_py:
            m_pair_y = re.search(r"两轴间距\s*([0-9]+(?:\.[0-9]+)?)\s*(毫米|米|mm|m)", s[m_py.end():])
            if m_pair_y:
                axis_spacings.append({
                    "from_axis": m_py.group(1),
                    "to_axis": m_py.group(2),
                    "distance_mm": round(_to_mm(m_pair_y.group(1), m_pair_y.group(2)), 3),
                    "source_line": idx,
                })

        # 6. 可选楼层完成面标高表（如“首层、二层、三层完成面标高依次为 0、3.9、7.2 米，闷顶层为 10.5 米”）
        m_seq = re.search(
            r"((?:[首一二三四五六七八九十]+层|闷顶层|屋顶层|屋面层)(?:、[首一二三四五六七八九十]+层|、闷顶层|、屋顶层|、屋面层)+)"
            r"完成面标高依次为\s*([0-9.、\s]+)\s*(毫米|米|mm|m)",
            s,
        )
        if m_seq:
            names = [n.strip() for n in m_seq.group(1).split("、") if n.strip()]
            vals = [v.strip() for v in re.split(r"[、\s]+", m_seq.group(2)) if v.strip()]
            u = m_seq.group(3)
            if len(names) == len(vals):
                for nm, vs in zip(names, vals):
                    elevations.append({
                        "storey_id": STOREY_NAME_TO_ID.get(nm, nm),
                        "storey_name": nm,
                        "elevation_mm": round(_to_mm(vs, u), 3),
                        "kind": "arch_finish",
                        "source_line": idx,
                    })
        # 补充同句中的“闷顶层为 10.5 米”等单项标高
        for m_single in re.finditer(
            r"(闷顶层|屋顶层|屋面层|最高屋脊)(?:完成面)?(?:标高)?为\s*([0-9]+(?:\.[0-9]+)?)\s*(毫米|米|mm|m)",
            s,
        ):
            nm = m_single.group(1)
            elevations.append({
                "storey_id": STOREY_NAME_TO_ID.get(nm, "RIDGE" if "屋脊" in nm else nm),
                "storey_name": nm,
                "elevation_mm": round(_to_mm(m_single.group(2), m_single.group(3)), 3),
                "kind": "ridge" if "屋脊" in nm else "arch_finish",
                "source_line": idx,
            })

    # 跨层轴系等价声明（如“1 轴与 D-1 轴共线”“A 轴位于 D-A 轴正北 10.000 米”）：
    #   地下室/塔楼分离的题用前缀不同的轴系命名同方向网格，题面以括号给出等价与平移。
    #   只做结构化提取，供 geo 层按“本层轴系→题面原点轴系 + 平移”重建坐标架；
    #   缺失时不猜测、不作为放宽任何几何门的理由。
    for idx, line in enumerate(lines, start=1):
        s = line.strip()
        if not s:
            continue
        for m_col in re.finditer(
            r"([0-9A-Za-z][0-9A-Za-z/\-]*)\s*轴与\s*([0-9A-Za-z][0-9A-Za-z/\-]*)\s*轴共线",
            s,
        ):
            axis_equivalences.append({
                "local_label": m_col.group(1),
                "ref_label": m_col.group(2),
                "relation": "collinear",
                "axis": None,
                "offset_mm": 0.0,
                "source_line": idx,
                "raw_text": s,
            })
        for m_off in re.finditer(
            r"([0-9A-Za-z][0-9A-Za-z/\-]*)\s*轴位于\s*([0-9A-Za-z][0-9A-Za-z/\-]*)\s*轴\s*"
            r"(正北|正南|正东|正西)\s*([0-9]+(?:\.[0-9]+)?)\s*(毫米|米|mm|m)",
            s,
        ):
            dir_ax = {"正北": "y", "正南": "y", "正东": "x", "正西": "x"}[m_off.group(3)]
            dir_sg = {"正北": 1.0, "正南": -1.0, "正东": 1.0, "正西": -1.0}[m_off.group(3)]
            axis_equivalences.append({
                "local_label": m_off.group(1),
                "ref_label": m_off.group(2),
                "relation": "offset",
                "axis": dir_ax,
                # local = ref + sign*dist（北/东为正）
                "offset_mm": dir_sg * round(_to_mm(m_off.group(4), m_off.group(5)), 3),
                "source_line": idx,
                "raw_text": s,
            })

    if unit_info is None:
        raise SpecValidationError(f"instruction.md 未找到图纸单位声明：{path}")
    if origin_info is None or pos_x_info is None or pos_y_info is None:
        raise SpecValidationError(f"instruction.md 未找到完整的原点轴或正 X/Y 方向声明：{path}")
    if not elevations:
        warnings.append("题规未直接给出各层标高表，后续需从立面/剖面图自动提取。")

    # 对参考轴距去重（保持顺序）
    seen_sp = set()
    unique_spacings = []
    for sp in axis_spacings:
        k = (sp["from_axis"], sp["to_axis"], sp["distance_mm"])
        if k not in seen_sp:
            seen_sp.add(k)
            unique_spacings.append(sp)

    return {
        "source_path": str(path),
        "unit": unit_info["unit"],
        "unit_info": unit_info,
        "allowed_schemas": allowed_schemas or ["IFC2X3", "IFC4"],
        "origin_axes": [origin_info["axis_a"], origin_info["axis_b"]],
        "origin_info": origin_info,
        "pos_x_axes": [pos_x_info["from_axis"], pos_x_info["to_axis"]],
        "pos_y_axes": [pos_y_info["from_axis"], pos_y_info["to_axis"]],
        "axis_spacings_mm": unique_spacings,
        "elevations_mm": elevations,
        "axis_equivalences": axis_equivalences,
        "warnings": warnings,
    }
