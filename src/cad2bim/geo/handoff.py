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


def stage_statuses(case_key, reports, downstream):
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
            passed = bool(report and report.get("ok") and case_key == "sample:001")
            rows.append(
                dict(
                    stage=stage_id,
                    status="通过" if passed else "缺失",
                    batch=report.get("run_id") if report else None,
                    note="" if passed else "P11–P20 只覆盖 001",
                )
            )
    return rows


def blocked_at(rows):
    for row in rows:
        if row["status"] == "缺失":
            return row["stage"]
    return None


def build(cases, reports, downstream, p20, input_checks):
    matrix = []
    for case in cases:
        rows = stage_statuses(case["case_key"], reports, downstream)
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
    upstream = sum(1 for row in matrix if not row["ready"] and row["blocked_at"] not in (None, "P01", "P02", "P03", "P04", "P05", "P06", "P07"))
    input_errors = sum(len(row["errors"]) for row in input_checks)
    gaps = [
        dict(id="G1", kind="漏建", count=p20["missing_structure"], note="柱 12、梁 11、板 11、基础 1、屋面 6、踏步 2、山墙 2 未进入 P19"),
        dict(id="G2", kind="范围", count=4, note="002–005 只到 P07；P11–P20 只有 001"),
        dict(id="G3", kind="范围", count=2, note="F1/F3 围护没有上游批次"),
        dict(id="G4", kind="未决", count=len(p20["unresolved"]) if "unresolved" in p20 else 6, note="6 个未决洞口保留墙洞"),
        dict(id="G5", kind="假设", count=2, note="墙高 3300 mm、平台板厚 120 mm 待人工确认"),
        dict(id="G6", kind="交付", count=1, note="P19/P20 未生成 IFC，正式导出待 P22"),
    ]
    commands = [
        "$env:PYTHONUTF8='1'",
        "$env:PYTHONPATH='src'",
        "python -m pytest -q",
        "python -m cad2bim.p21 --check",
        "& .\\P19_整楼合并去重.cmd --check",
        "& .\\P20_多建漏建与版本对比.cmd --check",
        "python tests/audit_p19.py artifacts/p19/sample/20261222-171545-050084",
        "python tests/audit_p20.py artifacts/p20/sample/20261222-173032-681732",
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
        p20_missing=p20["missing_structure"],
        ok=not input_errors,
    )
    handoff = dict(
        scope="001 全链路 P01–P20；002–005 仅到 P07",
        batches={
            **{key: reports[key].get("run_id") for key in UPSTREAM},
            **{key: (downstream[key].get("run_id") if downstream.get(key) else None) for key in ("P11", "P12", "P13", "P14", "P15", "P16", "P17", "P18", "P19", "P20")},
        },
        known_gaps=gaps,
        commands=commands,
        next_steps=[
            "把 P11–P13 的 45 个结构构件补入 P19 合并模型",
            "将 P14–P20 的围护链路扩展到 002–005",
            "P22 用 P21 矩阵作为初赛打包前的检查清单",
        ],
        note="P21 只读现有批次并校验输入；不重跑上游，不生成 IFC，不读参考模型。",
    )
    return matrix, input_checks, gaps, commands, summary, handoff


def demos():
    return [
        dict(id="D1", title="001 全链路", expect=dict(cases=5, full_chain=1, blocked=None), note="001 通过 P20，仍保留 45 个结构漏建。"),
        dict(id="D2", title="002 阻塞点", expect=dict(blocked="P11", upstream_only=4), note="002–005 只到 P07，P11 起缺失。"),
        dict(id="D3", title="输入校验", expect=dict(files=15, errors=0), note="五题各 3 份输入，共 15 个 SHA-256。"),
    ]
