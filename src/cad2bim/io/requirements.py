"""P01 题意检查。只从本题原文取值，未知条款交给人复核。"""

import re
from pathlib import Path
from typing import Callable

from cad2bim.exceptions import SpecValidationError
from cad2bim.io.spec_parser import _to_mm, parse_instruction


def require(condition, message):
    if not condition:
        raise SpecValidationError(message)


def field(lines, pattern, label):
    """必填条款必须能唯一定位，行号从标题算起，空行也计入。"""
    hits = [(n, m) for n, line in enumerate(lines, 1) for m in re.finditer(pattern, line)]
    require(len(hits) == 1, f"{label}缺失、重复或无法识别，请人工核查")
    return hits[0]


def source(lines, n):
    return {"source_line": n, "raw_text": lines[n - 1]}


def section(lines, heading):
    active = False
    for n, line in enumerate(lines, 1):
        if line.startswith("#"):
            active = line.strip("# ") == heading
        elif active and line.strip():
            yield n, line.strip()


def parse_special(sentence: str) -> dict:
    """离线规则按语义分支匹配，位置、数字及条件从原句中取出。"""
    match = re.fullmatch(
        r"(.+?楼梯)的踏步宽度，建筑详图为\s*(\d+)\s*毫米，结构梯板表为\s*(\d+)\s*毫米，两种尺寸均可，(栏杆随梯段布置)",
        sentence,
    )
    if match:
        place, a, b, condition = match.groups()
        return {
            "object": place + "踏步",
            "condition": condition,
            "options": [
                {"method": "建筑详图", "width_mm": int(a)},
                {"method": "结构梯板表", "width_mm": int(b)},
            ],
        }
    match = re.fullmatch(
        r"(.+?樘门)可按门表建成\s*(\d+)\s*毫米宽，也可按平面图建成\s*(\d+)\s*毫米宽", sentence
    )
    if match:
        place, a, b = match.groups()
        return {
            "object": place,
            "options": [{"method": "门表", "width_mm": int(a)}, {"method": "平面图", "width_mm": int(b)}],
        }
    match = re.fullmatch(
        r"(.+?卫生间)可按建筑图分层建板，也可按结构图建\s*(\d+)\s*毫米厚的降板，结构板顶标高为\s*(-?\d+(?:\.\d+)?)\s*(毫米|米)",
        sentence,
    )
    if match:
        place, thickness, top, unit = match.groups()
        return {
            "object": place,
            "options": [
                {"method": "建筑图分层建板"},
                {
                    "method": "结构图降板",
                    "thickness_mm": int(thickness),
                    "struct_top_z_mm": _to_mm(top, unit),
                },
            ],
        }
    match = re.fullmatch(r"(.+?栏板)可建为墙或栏杆，(.+)", sentence)
    if match:
        return {"object": match[1], "condition": match[2], "options": [{"method": "墙"}, {"method": "栏杆"}]}
    raise SpecValidationError(f"条款或许可选项不完整，请人工核查「{sentence}」")


def read_spec(path: Path, case_id: str, adapter: Callable = parse_special) -> dict:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    title_line, title = field(lines, r"^#\s+.*?(\d{3})\s*$", "标题题号")
    output_line, output = field(lines, r"(?:输出|提交)\s*[\x60]?(\d{3})\.ifc\b", "输出文件名")
    for n, match, label in [(title_line, title, "标题"), (output_line, output, "输出文件")]:
        require(match[1] == case_id, f"第 {n} 行{label}题号为 {match[1]}，目录为 {case_id}")
    spec = parse_instruction(path)
    evidence = {}

    def one(key, pattern, label):
        n, m = field(lines, pattern, label)
        evidence[key] = source(lines, n)
        return m

    one(
        "unit",
        r"(?:图纸|输入\s*DXF|DXF)[^。\n]{0,40}?单位为\s*(毫米|米|厘米|mm|cm|m)(?=[。，\s]|$)",
        "图纸单位",
    )
    formats = one(
        "allowed_schemas",
        r"文件仅支持\s*((?:IFC2X3|IFC4)(?:\s*或\s*(?:IFC2X3|IFC4))*)(?=[（。，\s]|$)",
        "IFC 版本",
    )
    units = one("output_units", r"可用(毫米|米)(?:或(毫米|米))?，并在文件中声明单位", "输出单位")
    required = one("required", r"建出([^。]+)。", "建模范围")
    excluded = one("exclusions", r"(?:^|。)([^。]+?)不用建。", "排除范围")
    level = one(
        "datum_mm",
        r"首层(?:建筑)?完成面(?:(?:标高)?为|\s*±\s*0(?:\.0+)?\s*对应\s*Z\s*=\s*)\s*(-?\d+(?:\.\d+)?)\s*(毫米|米)?",
        "标高基准",
    )
    for key, token in [
        ("origin_axes", "平面原点"),
        ("pos_x_axes", r"正\s*X\s*由"),
        ("pos_y_axes", r"正\s*Y\s*由"),
    ]:
        one(
            key, token, {"origin_axes": "原点轴号", "pos_x_axes": "正 X 方向", "pos_y_axes": "正 Y 方向"}[key]
        )
    xy = None
    if any(re.search(r"交点在建筑\s*DXF\s*中的坐标为", line) for line in lines):
        m = one(
            "optional_origin_xy_mm",
            r"交点在建筑\s*DXF\s*中的坐标为\s*[(（]\s*(-?\d+(?:\.\d+)?)[,，]\s*(-?\d+(?:\.\d+)?)\s*[)）]\s*(毫米|米)",
            "原点坐标",
        )
        xy = [_to_mm(v, m[3]) for v in m.groups()[:2]]
    ref_offset = (spec.get("origin_info") or {}).get("ref_storey_offset")

    spacings = spec["axis_spacings_mm"]
    distances: dict[tuple[str, ...], float] = {}
    for item in spacings:
        pair = tuple(sorted([item["from_axis"], item["to_axis"]]))
        distance = item["distance_mm"]
        require(
            distance > 0 and pair[0] != pair[1] and distances.setdefault(pair, distance) == distance,
            f"第 {item['source_line']} 行轴距异常或冲突",
        )
    for axis in ("pos_x_axes", "pos_y_axes"):
        # 可能由多段距离连到终点，例如 1→2→3。
        start, end = spec[axis]
        seen = {start}
        for _ in range(len(distances)):
            for a, b in distances:
                if a in seen or b in seen:
                    seen.update([a, b])
        direction = "X" if axis == "pos_x_axes" else "Y"
        require(start != end and end in seen, f"正 {direction} 方向的参考轴距不完整")
    for item in spacings + spec["elevations_mm"]:
        item["raw_text"] = lines[item["source_line"] - 1]

    exclusions = re.split("[、和]", excluded[1])
    options, restrictions = [], []
    special = list(section(lines, "本题图纸说明"))
    if any(s.strip("# ") == "本题图纸说明" for s in lines):
        require(special, "本题图纸说明为空，请人工核查")
    for n, line in special:
        for sentence in filter(None, map(str.strip, line.split("。"))):
            if sentence.startswith("只建"):
                restrictions.append({"rule": sentence, **source(lines, n)})
            elif sentence.endswith("不在本题范围内"):
                exclusions.extend(
                    sentence.removeprefix("图中的").removesuffix("不在本题范围内").split("及其")
                )
                evidence["extra_exclusions"] = source(lines, n)
            else:
                try:
                    choice = adapter(sentence)
                except SpecValidationError as exc:
                    raise SpecValidationError(f"第 {n} 行{exc}") from exc
                require(len(choice["options"]) == 2, f"第 {n} 行{choice['object']}缺少选项")
                for option in choice["options"]:
                    require(
                        all(option.get(k, 1) > 0 for k in ("width_mm", "thickness_mm")),
                        f"第 {n} 行{choice['object']}尺寸不合法",
                    )
                options.append({**choice, **source(lines, n)})

    evidence["case_id"] = source(lines, title_line)
    evidence["output_file"] = source(lines, output_line)
    rules = [source(lines, n) for heading in ("建模范围", "建模要求") for n, _ in section(lines, heading)]
    require(any(True for _ in section(lines, "建模要求")), "缺少建模要求，请人工核查")
    require(any(True for _ in section(lines, "建模范围")), "缺少建模范围，请人工核查")
    spec.update(
        case_id=case_id,
        output_file=output[1] + ".ifc",
        allowed_schemas=re.split(r"\s*或\s*", formats[1]),
        output_units=[{"米": "m", "毫米": "mm"}[u] for u in units.groups() if u],
        required=re.split("[、和]", required[1]),
        exclusions=exclusions,
        origin_rule=spec["origin_info"]["storey_hint"] + " " + " × ".join(spec["origin_axes"]),
        optional_origin_xy_mm=xy,
        ref_storey_offset=ref_offset,
        datum_mm=_to_mm(level[1], level[2] or "毫米"),
        competition_pack=any("严禁人工翻模" in line or "初赛阶段" in line for line in lines),
        choices=options,
        restrictions=restrictions,
        rules=rules,
        source_lines=evidence,
    )
    return spec
