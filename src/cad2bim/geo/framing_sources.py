"""以 P11 交付批次为起点取得 P04–P07 视图和五层卫生间开发方案。"""

from pathlib import Path
import re
import hashlib
import json

from shapely import Point, Polygon

from cad2bim.geo.column_sections import require, one, verify_transform, transform, axes_for
from cad2bim.geo.framing import part
from cad2bim.ifc_engine.readback import digest
from cad2bim.p02 import load


class DrawingSet:
    def __init__(self, report, cid, sid, *, allow_xy_only=False):
        report = report.resolve()
        r = load(report)
        self.cid = cid
        self.sid = sid
        self.allow_xy_only = allow_xy_only
        self.key = r["pack_id"] + ":" + cid
        require(
            report.name == "report.json"
            and r["version"] == "P07.1"
            and r["unit"] == "mm"
            and r["run_id"] == report.parent.name
            and self.key in r["complete_cases"],
            "P07 批次不符",
        )
        folder = report.parent / cid
        self.fr = load(folder / "frames.json")
        self.lv = load(folder / "elevations.json")
        self.floor = one((f for f in self.lv["floors"] if f["storey_id"] == sid), "楼层")
        if allow_xy_only and sid == "F1":
            require(self.floor.get("arch_finish_z_mm") is not None, "首层建筑完成面标高未就绪")
        else:
            require(not self.floor["issues"] and self.floor["struct_top_z_mm"] is not None, "标高未就绪")
        for d in [self.fr, self.lv]:
            require(
                d["version"] == r["version"]
                and d["unit"] == "mm"
                and d["case_key"] == self.key
                and d["run_id"] == r["run_id"]
                and d["p01_run"] == r["p01_run"],
                "图纸定位与标高串批",
            )
        self.roots = {}
        for tag in ("p04", "p05", "p06"):
            path = Path(r[tag + "_report"])
            info = load(path)
            require(
                info["run_id"] == self.fr[tag + "_run"] == self.lv[tag + "_run"] == path.parent.name
                and info["pack_id"] == r["pack_id"]
                and info["unit"] == "mm"
                and info["p01_run"] == r["p01_run"]
                and info["version"] == tag.upper() + ".1",
                "上游不一致 " + tag,
            )
            self.roots[tag] = path.parent / cid
        self.p1 = report.parents[3] / "p01" / r["pack_id"] / r["p01_run"]
        case = one(
            (e for e in load(self.p1 / "manifest.json")["cases"] if e["case_key"] == self.key), "原始题包"
        )
        self.hashes = case["sha256"]
        self.source = self.p1 / cid / "source"
        self.dxf = self.source / "input/structure.dxf"
        self.spec = load(self.p1 / cid / "spec.json")
        for file, key in (
            (self.dxf, "struct_dxf"),
            (self.source / "input/architecture.dxf", "arch_dxf"),
            (self.source / "instruction.md", "instruction_md"),
        ):
            require(digest(file) == self.hashes[key], "P01 输入指纹不符")
        self.cache = {}

    def view(self, title, discipline="structure"):
        pair = one(
            (
                p
                for p in self.fr["pairs"]
                if p["storey_id"] == self.sid and title in self.fr["views"][p["structure"]]["title"]
            ),
            "同层视图 " + title,
        )
        require(
            pair["xy_status"] == "通过" and (pair["ready_3d"] or (self.allow_xy_only and self.sid == "F1")),
            "P07 配准暂缓",
        )
        vid = pair[discipline]
        v = self.fr["views"][vid]
        matrix = pair["struct_to_global" if discipline == "structure" else "arch_to_global"]
        verify_transform(matrix)
        data = self.roots["p04"] / discipline / "flat_geometry.json"
        index = load(self.roots["p05"] / discipline / "views.json")
        grids = load(self.roots["p06"] / discipline / "grids.json")
        require(
            Path(index["source"]).resolve() == data.resolve()
            and grids["p05_run"] == self.fr["p05_run"]
            and all(
                t["case_key"] == self.key and t["unit"] == "mm" and t["p04_run"] == self.fr["p04_run"]
                for t in (index, grids)
            ),
            "图纸来源不符",
        )
        frame = one((t for t in index["views"] if t["view_id"] == vid and not t["exclusion"]), "图框")
        grid = one((t for t in grids["views"] if t["view_id"] == vid and not t["hold_reason"]), "轴网")
        require(
            frame["bbox_mm"] == grid["bbox_mm"] == v["bbox_mm"] and frame["title"] == v["title"], "图框不一致"
        )
        cross = one((t for t in grid["intersections"] if t["labels"] == self.spec["origin_axes"]), "原点")
        require(max(map(abs, transform(matrix, cross["point_mm"]))) <= 0.01, "原点与同名轴不符")
        if discipline not in self.cache:
            self.cache[discipline] = load(data)
        x, y, u, w = v["bbox_mm"]
        rows = []
        for e in self.cache[discipline]:
            if x <= e["bbox_mm"][0] <= u and y <= e["bbox_mm"][1] <= w:
                rows.append(
                    dict(
                        e,
                        at=transform(matrix, e.get("anchor_mm", e["bbox_mm"])),
                        paths=[[transform(matrix, q) for q in path] for path in e["paths_mm"]],
                    )
                )
        ctx = dict(
            sid=self.sid,
            view=vid,
            sheet=v["sheet_number"],
            pair=pair["pair_id"],
            top=self.floor["struct_top_z_mm"],
            axes=axes_for(grid, cross),
            title=v["title"],
        )
        return rows, ctx

    def view_by_id(self, vid, discipline="structure"):
        """优先复用 P07 已配准的视图变换矩阵（含 axis_remap），未配对时回退 view_by_sheet。"""
        matched_pairs = [
            p
            for p in self.fr["pairs"]
            if p["storey_id"] == self.sid and p[discipline] == vid and p["xy_status"] == "通过"
        ]
        if matched_pairs:
            pair = matched_pairs[0]
            require(pair["ready_3d"] or (self.allow_xy_only and self.sid == "F1"), "P07 配准暂缓")
            v = self.fr["views"][vid]
            matrix = pair["struct_to_global" if discipline == "structure" else "arch_to_global"]
            verify_transform(matrix)
            data = self.roots["p04"] / discipline / "flat_geometry.json"
            index = load(self.roots["p05"] / discipline / "views.json")
            grids = load(self.roots["p06"] / discipline / "grids.json")
            frame = one((t for t in index["views"] if t["view_id"] == vid and not t["exclusion"]), "图框")
            remap = pair.get("axis_remap")
            if remap:
                grid = one((t for t in grids["views"] if t["view_id"] == vid), "轴网")
            else:
                grid = one((t for t in grids["views"] if t["view_id"] == vid and not t["hold_reason"]), "轴网")
            require(frame["bbox_mm"] == grid["bbox_mm"] == v["bbox_mm"], "图框不一致")
            if remap:
                origin_ref = None
                for q in grid["intersections"]:
                    if max(map(abs, transform(matrix, q["point_mm"]))) <= 0.05:
                        origin_ref = q
                        break
                cross = origin_ref or grid["intersections"][0]
            else:
                cross = one((t for t in grid["intersections"] if t["labels"] == self.spec["origin_axes"]), "原点")
                require(max(map(abs, transform(matrix, cross["point_mm"]))) <= 0.01, "原点与同名轴不符")
            if discipline not in self.cache:
                self.cache[discipline] = load(data)
            x, y, u, w = v["bbox_mm"]
            rows = []
            for e in self.cache[discipline]:
                if x <= e["bbox_mm"][0] <= u and y <= e["bbox_mm"][1] <= w:
                    rows.append(
                        dict(
                            e,
                            at=transform(matrix, e.get("anchor_mm", e["bbox_mm"])),
                            paths=[[transform(matrix, q) for q in path] for path in e["paths_mm"]],
                        )
                    )
            ctx = dict(
                sid=self.sid,
                view=vid,
                sheet=v["sheet_number"],
                pair=pair["pair_id"],
                top=self.floor["struct_top_z_mm"],
                axes=axes_for(grid, cross),
                title=v["title"],
                axis_remap=bool(remap),
            )
            return rows, ctx
        index = load(self.roots["p05"] / discipline / "views.json")
        frame = one((t for t in index["views"] if t["view_id"] == vid and not t["exclusion"]), "图框 " + str(vid))
        return self.view_by_sheet(frame["sheet_number"], discipline=discipline)

    def view_by_sheet(self, sheet_number, discipline="structure"):
        """用于无建筑图配对的结构层（如闷顶层 GS-13/GS-21），按 P06 全部命名交点对齐至全局原点。"""
        data = self.roots["p04"] / discipline / "flat_geometry.json"
        index = load(self.roots["p05"] / discipline / "views.json")
        grids = load(self.roots["p06"] / discipline / "grids.json")
        require(
            Path(index["source"]).resolve() == data.resolve()
            and grids["p05_run"] == self.fr["p05_run"]
            and all(
                t["case_key"] == self.key and t["unit"] == "mm" and t["p04_run"] == self.fr["p04_run"]
                for t in (index, grids)
            ),
            "图纸来源不符",
        )
        frame = one(
            (t for t in index["views"] if t["sheet_number"] == sheet_number and not t["exclusion"]),
            "图框 " + sheet_number,
        )
        vid = frame["view_id"]
        grid = one((t for t in grids["views"] if t["view_id"] == vid and not t["hold_reason"]), "轴网 " + sheet_number)
        require(frame["bbox_mm"] == grid["bbox_mm"], "图框不一致 " + sheet_number)
        cross = one((t for t in grid["intersections"] if t["labels"] == self.spec["origin_axes"]), "原点 " + sheet_number)
        ox, oy = cross["point_mm"]
        matrix = [[1.0, 0.0, -ox], [0.0, 1.0, -oy], [0.0, 0.0, 1.0]]
        verify_transform(matrix)
        # 交叉核对同名主轴交点与参考已配准楼层（若存在）的一致性。
        ref_pairs = [p for p in self.fr["pairs"] if p["ready_3d"] and p["xy_status"] == "通过"]
        if ref_pairs:
            ref_pair = ref_pairs[0]
            ref_grid = one(
                (t for t in grids["views"] if t["view_id"] == ref_pair[discipline]),
                "参考轴网",
            )
            ref_map = {
                tuple(q["labels"]): transform(ref_pair["struct_to_global" if discipline == "structure" else "arch_to_global"], q["point_mm"])
                for q in ref_grid["intersections"]
            }
            shared = [q for q in grid["intersections"] if tuple(q["labels"]) in ref_map]
            require(len(shared) >= 6, "同名主轴交点不足 " + sheet_number)
            for q in shared:
                got = transform(matrix, q["point_mm"])
                want = ref_map[tuple(q["labels"])]
                require(
                    ((got[0] - want[0]) ** 2 + (got[1] - want[1]) ** 2) ** 0.5 <= 0.01,
                    "辅助对齐轴网超差 " + sheet_number,
                )
        if discipline not in self.cache:
            self.cache[discipline] = load(data)
        x, y, u, w = frame["bbox_mm"]
        rows = []
        for e in self.cache[discipline]:
            if x <= e["bbox_mm"][0] <= u and y <= e["bbox_mm"][1] <= w:
                rows.append(
                    dict(
                        e,
                        at=transform(matrix, e.get("anchor_mm", e["bbox_mm"])),
                        paths=[[transform(matrix, q) for q in path] for path in e["paths_mm"]],
                    )
                )
        ctx = dict(
            sid=self.sid,
            view=vid,
            sheet=frame["sheet_number"],
            pair=f"{self.sid}-GRID-{sheet_number}",
            top=self.floor["struct_top_z_mm"],
            axes=axes_for(grid, cross),
            title=frame["title"],
        )
        return rows, ctx


def choose_drop(drawings, plan_path):
    plan = load(plan_path)
    ev = load(plan_path.with_name("evidence.json"))
    check = {k: v for k, v in ev.items() if k != "batch"}
    fingerprint = hashlib.sha256(json.dumps(check, sort_keys=True, allow_nan=False).encode()).hexdigest()
    require(
        plan["mode"] == "development"
        and plan["batch"] == ev["batch"] == fingerprint
        and plan["p01_run"] == ev["p01_run"]
        and plan["pack_id"] == ev["pack_id"] == drawings.p1.parent.name,
        "只接受同一开发试验的计划与证据",
    )
    case = one((c for c in ev["cases"] if c["case_key"] == drawings.key), "决策证据")
    require(case["sha256"] == drawings.hashes, "决策批次与 P07 原始输入不同")
    pick = one((c for c in plan["cases"] if c["case_key"] == drawings.key), "题号决策")
    rule = one((c for c in drawings.lv["local_options"] if c["method"] == "结构图降板"), "降板规则")
    choice = one((c for c in pick["choices"] if c["object"] == rule["scope"]), "卫生间互斥选择")
    options = one((o for o in drawings.spec["choices"] if o["object"] == rule["scope"]), "题面选项")
    group = one((g for g in case["groups"] if g["id"] == choice["id"]), "开发许可")
    raw = (drawings.source / "instruction.md").read_text("utf-8-sig").splitlines()[choice["source_line"] - 1]
    require(
        choice["selected"] == "B"
        and choice["option"] == options["options"][1] == group["options"][1]
        and options["raw_text"] == raw == rule["source"]["text"]
        and all(choice["option"][k] == rule[k] for k in ("method", "thickness_mm", "struct_top_z_mm")),
        "未明确选择结构降板或题面不一致，禁止叠加分层板",
    )
    return dict(choice, mode=plan["mode"], p01_run=plan["p01_run"], batch=plan["batch"])


def bathrooms(rows, arch, ctx, choice):
    rooms = [
        r
        for r in arch
        if r["type"] == "TEXT"
        and re.fullmatch(r"[男女]?(?:厕所?|卫生间|洗手间|卫生室|WC)", r["text"].strip(), re.I)
    ]
    require(len(rooms) >= 2, "缺建筑卫生间文字")
    groups = []
    for hatch in rows:
        if hatch["type"] != "HATCH" or not hatch["insert_path"]:
            continue
        shapes = [Polygon(path) for path in hatch["paths"] if len(path) >= 4]
        if all(any(p.contains(Point(r["at"])) for p in shapes) for r in rooms):
            groups.append((hatch, shapes))
    hatch, shapes = one(groups, "覆盖两个卫生间的结构填充组")
    opt = choice["option"]
    require(choice["selected"] == "B" and opt["method"] == "结构图降板", "分层方案与结构方案互斥")
    top = opt["struct_top_z_mm"]
    require(top < ctx["top"], "降板必须低于结构层基准")
    output = []
    for i, shape in enumerate(shapes, 1):
        require(
            shape.is_valid
            and shape.area > 0
            and not any(shape.intersection(other).area > 0 for other in shapes[: i - 1]),
            "降板分区重叠或无效",
        )
        edge = one(
            (
                e
                for e in rows
                if e["insert_path"] == hatch["insert_path"]
                and e["type"] == "LWPOLYLINE"
                and e.get("closed")
                and shape.equals(Polygon(e["paths"][0]))
            ),
            "填充与闭合边界",
        )
        output.append(
            part(
                f"{ctx['sid']}-WC-{i:02}",
                "slab",
                shape,
                top,
                opt["thickness_mm"],
                ctx,
                edge["id"],
                hatch=hatch["id"],
                rooms=[
                    dict(id=r["id"], name=r["text"], xy_mm=r["at"])
                    for r in rooms
                    if shape.contains(Point(r["at"]))
                ],
                option=choice["selected"],
                drop_mm=ctx["top"] - top,
                group=choice["id"],
            )
        )
        if not output[-1]["provenance"]["rooms"]:
            output[-1]["warnings"].append("同组结构填充分区，内部无独立房名落点，需人工核实")
    return output
