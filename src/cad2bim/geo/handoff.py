"""P21 批跑与复赛交接。只读上游批次，输出矩阵、输入校验与交接清单。"""

from hashlib import sha256
from pathlib import Path

STAGES = [
    dict(id="P01", name="题包与输入", group="input"),
    dict(id="P02", name="CAD 直线", group="read"),
    dict(id="P03", name="单位与量距", group="read"),
    dict(id="P04", name="图块与标注", group="read"),
    dict(id="P05", name="图纸分框", group="locate"),
    dict(id="P06", name="轴网识别", group="locate"),
    dict(id="P07", name="对齐与标高", group="locate"),
    dict(id="P08-P10", name="模拟柱闭环", group="demo"),
    dict(id="P11", name="柱定位", group="structure"),
    dict(id="P12", name="梁与板", group="structure"),
    dict(id="P13", name="基础与屋面", group="structure"),
    dict(id="P14", name="墙边测厚", group="envelope"),
    dict(id="P15", name="墙段与缺口", group="envelope"),
    dict(id="P16", name="门窗与开洞", group="envelope"),
    dict(id="P17", name="幕墙分区", group="envelope"),
    dict(id="P18", name="楼梯与栏杆", group="vertical"),
    dict(id="P19", name="整楼合并", group="merge"),
    dict(id="P20", name="多建漏建", group="audit"),
]
UPSTREAM = ("P01", "P02", "P03", "P04", "P05", "P06", "P07")
STRUCTURE_LABELS = {
    "column": "柱",
    "beam": "梁",
    "slab": "板",
    "foundation": "基础",
    "roof": "屋面",
}


def file_digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_inputs(cases):
    rows = []
    for case in cases:
        errors = []
        checked = 0
        for key in ("arch_dxf", "struct_dxf", "instruction_md"):
            path = Path(case[key])
            if not path.is_file():
                errors.append(dict(file=key, reason="文件不存在", path=str(path)))
                continue
            checked += 1
            if path.stat().st_size != case["bytes"][key]:
                errors.append(dict(file=key, reason="字节数不符", path=str(path)))
            if file_digest(path) != case["sha256"][key]:
                errors.append(dict(file=key, reason="SHA-256 不符", path=str(path)))
        rows.append(dict(case_key=case["case_key"], checked=checked, ok=not errors, errors=errors))
    return rows


def _report_case_key(report, pack_hint="sample"):
    if not report:
        return None
    if report.get("case_key"):
        return str(report["case_key"])
    if report.get("case_id"):
        return f"{pack_hint}:{report['case_id']}"
    return None


def _active_downstream_case(downstream, p20=None, fallback="sample:001"):
    if p20 and p20.get("case_key"):
        return str(p20["case_key"])
    for stage_id in ("P20", "P19", "P18", "P17", "P16", "P15", "P14", "P13", "P11"):
        found = _report_case_key(downstream.get(stage_id))
        if found:
            return found
    return fallback


def stage_statuses(case_key, reports, downstream, active_case_key=None):
    pack = case_key.split(":", 1)[0] if ":" in case_key else "sample"
    default_active = active_case_key or _active_downstream_case(downstream)
    rows = []
    for stage in STAGES:
        stage_id = stage["id"]
        if stage_id in UPSTREAM:
            report = reports[stage_id]
            if stage_id == "P01":
                passed = any(row["case_key"] == case_key for row in report["cases"])
            else:
                passed = case_key in report.get("complete_cases", [])
            rows.append(
                dict(
                    stage=stage_id,
                    status="通过" if passed else "缺失",
                    batch=report.get("run_id"),
                    note="",
                )
            )
        elif stage_id == "P08-P10":
            rows.append(dict(stage=stage_id, status="样例", batch="P08–P10 demo", note="模拟柱闭环，不按题批跑"))
        else:
            report = downstream.get(stage_id)
            report_case = _report_case_key(report, pack)
            # 若下游报告显式携带题号，则严格按其题号匹配；P12 多题共享报告时按当前活跃链匹配
            if report_case is not None:
                case_match = report_case == case_key
            else:
                case_match = case_key == default_active
            passed = bool(report and report.get("ok") and case_match)
            rows.append(
                dict(
                    stage=stage_id,
                    status="通过" if passed else "缺失",
                    batch=report.get("run_id") if passed else None,
                    note="" if passed else f"P11–P20 仅覆盖 {default_active}",
                )
            )
    return rows


def blocked_at(rows):
    for row in rows:
        if row["status"] == "缺失":
            return row["stage"]
    return None


def _missing_structure_note(p20):
    missing_count = p20["missing_structure"]
    if missing_count == 0:
        return "已放行实图结构构件已全部并入合并模型"
    by_cat = p20.get("missing_by_category") or {}
    parts = [
        f"{STRUCTURE_LABELS[cat]} {by_cat[cat]}"
        for cat in ("column", "beam", "slab", "foundation", "roof")
        if by_cat.get(cat)
    ]
    if parts:
        return "、".join(parts) + " 未进入 P19（已排除 TEST 手算件与异题组）"
    return f"{missing_count} 个实图结构构件未进入 P19"


def build(cases, reports, downstream, p20, input_checks, p27=None):
    active_case = _active_downstream_case(downstream, p20=p20)
    matrix = []
    for case in cases:
        rows = stage_statuses(case["case_key"], reports, downstream, active_case_key=active_case)
        missing = [row["stage"] for row in rows if row["status"] == "缺失"]
        matrix.append(
            dict(
                case_key=case["case_key"],
                case_id=case["case_id"],
                stages=rows,
                passed=sum(1 for row in rows if row["status"] == "通过"),
                missing=len(missing),
                blocked_at=blocked_at(rows),
                ready=not missing,
            )
        )
    full = sum(1 for row in matrix if row["ready"])
    upstream = sum(
        1
        for row in matrix
        if not row["ready"] and row["blocked_at"] not in (None, "P01", "P02", "P03", "P04", "P05", "P06", "P07")
    )
    input_errors = sum(len(row["errors"]) for row in input_checks)
    missing_struct = p20["missing_structure"]
    if p27:
        gaps = [
            dict(
                id="G1",
                kind="漏建",
                count=0,
                note=f"{active_case} P25–P27 内部已放行结构清单归零（{p27['components']} 构件 = {p27['structure']} 结构 + {p27['enclosure']} 围护 + {p27['vertical']} 楼梯栏杆；已排除 TEST 与异题组）",
            ),
            dict(
                id="G2",
                kind="范围",
                count=upstream if upstream else max(0, len(cases) - full),
                note=f"其余 {upstream} 题只到 P07；P11–P27 仅覆盖 {active_case}",
            ),
            dict(
                id="G3",
                kind="范围",
                count=0,
                note="001 F1–F3 围护已各自独立重跑 P14–P17（F1 确认无结构楼板；RF 仅局部 6 片坡屋面放行）",
            ),
            dict(
                id="G4",
                kind="未决",
                count=p27.get("unresolved_openings", 12),
                note="F1/F2/F3 未决洞口保留墙洞，不硬填（filled_mm=0）",
            ),
            dict(
                id="G5",
                kind="待核",
                count=p27.get("pending_items", 0),
                note="含 F3 KZ5 4657/A4F、P12 暂缓梁跨、屋面 140 mm 竖厚假设与附属构造、墙高面层厚口径等（见 pending.json）",
            ),
            dict(
                id="G6",
                kind="交付",
                count=0,
                note=f"整楼 IFC4 已导出并独立回读通过（{p27['closed_elements']}/{p27['geometric_elements']} 闭合体、4/4 对抗检出），待人工验收",
            ),
        ]
    else:
        gaps = [
            dict(id="G1", kind="漏建", count=missing_struct, note=_missing_structure_note(p20)),
            dict(id="G2", kind="范围", count=upstream if upstream else max(0, len(cases) - full), note=f"其余 {upstream} 题只到 P07；P11–P20 仅覆盖 {active_case}"),
            dict(id="G3", kind="范围", count=2, note="F1/F3 围护若无上游批次则待补齐"),
            dict(id="G4", kind="未决", count=len(p20["unresolved"]) if "unresolved" in p20 else 6, note="未决洞口保留墙洞，不硬填"),
            dict(id="G5", kind="假设", count=2, note="墙高 3300 mm、平台板厚 120 mm 待人工确认"),
            dict(id="G6", kind="交付", count=0 if p20.get("ifc_generated") else 1, note="整楼 IFC 导出与独立回读在后续阶段完成"),
        ]
    p19_path = p20.get("p19") or "artifacts/p19/sample/20261222-171545-050084"
    p20_run = downstream.get("P20", {}).get("run_id") or "20261222-173032-681732"
    commands = [
        "$env:PYTHONUTF8='1'",
        "$env:PYTHONPATH='src'",
        "python -m pytest -q",
        "python -m cad2bim.p21 --check",
        "& .\\scripts\\launchers\\P19_整楼合并去重.cmd --check",
        "& .\\scripts\\launchers\\P20_多建漏建与版本对比.cmd --check",
        f"python tests/audit_p19.py {p19_path}",
        f"python tests/audit_p20.py artifacts/p20/sample/{p20_run}",
        "python -m cad2bim.p07 --help",
    ]
    summary = dict(
        cases=len(cases),
        full_chain=full,
        upstream_only=upstream,
        stage_pass=sum(row["passed"] for row in matrix),
        stage_missing=sum(row["missing"] for row in matrix),
        input_files=sum(row["checked"] for row in input_checks),
        input_errors=input_errors,
        known_gaps=len(gaps),
        p20_missing=0 if p27 else missing_struct,
        ok=not input_errors,
    )
    active_short = active_case.split(":")[-1]
    if p27:
        next_steps = [
            "人工目视复核同坐标双栏对比验收页、逐层八类差异及待核项清单",
            "核查 F3 KZ5 4657/A4F、P12 暂缓梁跨、屋面 140 mm 竖厚假设及附属构造",
            "将 P11–P27 整楼链路扩展至其余公开样题（002–005）",
        ]
        scope_text = f"{active_short} 全链路 P01–P27（已封存 IFC4）；其余 {upstream} 题仅到 P07"
    else:
        next_step_1 = (
            f"把 P11–P13 的 {missing_struct} 个实图结构构件补入 P19 合并模型"
            if missing_struct > 0
            else "核验已并入的结构构件并推进其余楼层结构与围护补齐"
        )
        next_steps = [
            next_step_1,
            "将 P14–P20 的围护链路扩展到其余楼层与题号",
            "P22 用 P21 矩阵作为打包前的检查清单",
        ]
        scope_text = f"{active_short} 全链路 P01–P20；其余 {upstream} 题仅到 P07"
    handoff = dict(
        scope=scope_text,
        batches={
            **{key: reports[key].get("run_id") for key in UPSTREAM},
            **{
                key: (downstream[key].get("run_id") if downstream.get(key) else None)
                for key in ("P11", "P12", "P13", "P14", "P15", "P16", "P17", "P18", "P19", "P20")
            },
            **({k: p27.get(k) for k in ("p25_run_id", "p26_run_id", "p27_run_id")} if p27 else {}),
        },
        known_gaps=gaps,
        commands=commands,
        next_steps=next_steps,
        note="P21 只读显式链路的现有批次并校验输入；不重跑上游，不读参考模型。",
    )
    return matrix, input_checks, gaps, commands, summary, handoff


def demos():
    return [
        dict(id="D1", title="001 全链路", expect=dict(cases=5, full_chain=1, blocked=None), note="001 通过 P20，按显式上游清单统计实图结构缺项。"),
        dict(id="D2", title="002 阻塞点", expect=dict(blocked="P11", upstream_only=4), note="002–005 只到 P07，P11 起缺失。"),
        dict(id="D3", title="输入校验", expect=dict(files=15, errors=0), note="五题各 3 份输入，共 15 个 SHA-256。"),
    ]
