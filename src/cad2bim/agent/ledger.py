# -*- coding: utf-8 -*-
"""
Prospective Relation Demand Agenda (Q), Authorized Edit Scope Guard (Omega_i),
and Truth-Maintenance Dependency Revalidation (D_i) for `cad2bim.agent`.

Architectural groundings:
- BlueprintAgent v1 (arXiv:2609.07362) & v2 (arXiv:2612.26617):
  * Persistent deterministic demand IDs (iota_i) tracking cross-view & cross-discipline
    requirements (`layer_map`, `schedule_bind`, `dual_level`, `axis_adjudicate`,
    `column_continuity`, `beam_span_check`);
  * Hard Coordinate Iron Law: NO requirement and NO patch may ever mutate raw
    geometry coordinates (`profile_mm`, `holes_mm`, `vertices_mm`, `faces`,
    `centerline_mm`, `void_profile_mm`);
  * Transactional all-or-nothing patch application within authorized scope `Omega_i`;
  * Cycle-safe transitive dependency invalidation (`D_i`) flipping downstream
    dependent requirements back to `"pending"` while leaving unrelated items untouched.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
import math
from typing import Any

from shapely.geometry import LineString, Polygon
from shapely.strtree import STRtree

# Hard Coordinate Iron Law: raw geometry fields are unconditionally forbidden in Omega_i & patches.
FORBIDDEN_GEOMETRY_FIELDS: frozenset[str] = frozenset({
    "profile_mm",
    "holes_mm",
    "vertices_mm",
    "faces",
    "centerline_mm",
    "void_profile_mm",
})

# Dimension fields that must remain strictly positive and finite when patched.
_POSITIVE_DIMENSION_FIELDS: frozenset[str] = frozenset({
    "section_h_mm",
    "section_b_mm",
    "height_mm",
    "width_mm",
    "thickness_mm",
    "depth_mm",
})

# All fields that strictly require a finite numeric value when patched.
_NUMERIC_REQUIRED_FIELDS: frozenset[str] = _POSITIVE_DIMENSION_FIELDS | frozenset({
    "z_top_mm",
    "z_bottom_mm",
    "storey_struct_top_z_mm",
    "sill_mm",
    "sill_height_mm",
})

_PATCH_META_KEYS: frozenset[str] = frozenset({
    "element_id",
    "provenance_note",
    "note",
    "reason",
})

VALID_REQUIREMENT_KINDS: frozenset[str] = frozenset({
    "layer_map",
    "schedule_bind",
    "dual_level",
    "axis_adjudicate",
    "column_continuity",
    "beam_span_check",
    "opening_sill_verify",
    "revision_scope_verify",
})

INFERRED_SILL_SOURCES: frozenset[str] = frozenset({
    "code_full_height_rule",
    "code_high_window_rule",
})

VALID_REQUIREMENT_STATUSES: frozenset[str] = frozenset({
    "pending",
    "satisfied",
    "conflict",
    "deferred",
})

VALID_VALIDATOR_FAMILIES: frozenset[str] = frozenset({
    "C_axis",
    "C_geo",
    "C_anno",
    "C_3D",
})

VALID_SEVERITIES: frozenset[str] = frozenset({
    "HIGH",
    "MEDIUM",
    "LOW",
})


class ScopeViolationError(ValueError):
    """Raised when a requirement or patch violates the authorized edit scope Omega_i."""

    def __init__(
        self,
        message: str,
        *,
        req_id: str | None = None,
        element_id: str | None = None,
        field_name: str | None = None,
        reason: str | None = None,
    ) -> None:
        super().__init__(message)
        self.req_id = req_id
        self.element_id = element_id
        self.field_name = field_name
        self.reason = reason or message


@dataclass
class RelationRequirement:
    """Persistent prospective relation demand item in agenda Q."""

    req_id: str
    kind: str
    status: str = "pending"
    authorized_scope: set[str] = field(default_factory=set)
    depends_on: list[str] = field(default_factory=list)
    target_element_ids: list[str] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.req_id = str(self.req_id).strip()
        if not self.req_id:
            raise ValueError("RelationRequirement.req_id must be non-empty")
        self.kind = str(self.kind).strip()
        if not self.kind:
            raise ValueError("RelationRequirement.kind must be non-empty")
        if self.status not in VALID_REQUIREMENT_STATUSES:
            raise ValueError(
                f"Invalid requirement status {self.status!r}; expected one of {sorted(VALID_REQUIREMENT_STATUSES)}"
            )
        self.authorized_scope = {str(k) for k in (self.authorized_scope or set())}
        forbidden_hit = sorted(self.authorized_scope & FORBIDDEN_GEOMETRY_FIELDS)
        if forbidden_hit:
            raise ScopeViolationError(
                f"Requirement {self.req_id} cannot authorize forbidden geometry field(s): {forbidden_hit}",
                req_id=self.req_id,
                field_name=forbidden_hit[0],
                reason=f"forbidden_geometry_scope:{','.join(forbidden_hit)}",
            )
        self.depends_on = list(dict.fromkeys(str(d) for d in (self.depends_on or []) if d))
        self.target_element_ids = list(
            dict.fromkeys(str(e) for e in (self.target_element_ids or []) if e)
        )
        if self.evidence is None:
            self.evidence = {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "req_id": self.req_id,
            "kind": self.kind,
            "status": self.status,
            "authorized_scope": sorted(self.authorized_scope),
            "depends_on": list(self.depends_on),
            "target_element_ids": list(self.target_element_ids),
            "evidence": dict(self.evidence),
        }


@dataclass
class ConflictItem:
    """Structured diagnostic emitted by one of the 4 structural validator families."""

    conflict_id: str
    validator_family: str
    code: str
    severity: str
    storey_id: str | None = None
    element_ids: list[str] = field(default_factory=list)
    bbox_mm: list[float] | None = None
    metric_mm: float | None = None
    message: str = ""
    req_id: str | None = None
    resolved: bool = False
    resolution: dict[str, Any] | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.validator_family not in VALID_VALIDATOR_FAMILIES:
            raise ValueError(
                f"Invalid validator_family {self.validator_family!r}; expected one of {sorted(VALID_VALIDATOR_FAMILIES)}"
            )
        if self.severity not in VALID_SEVERITIES:
            raise ValueError(
                f"Invalid severity {self.severity!r}; expected one of {sorted(VALID_SEVERITIES)}"
            )
        self.element_ids = [str(e) for e in (self.element_ids or []) if e]
        if self.bbox_mm is not None:
            self.bbox_mm = [round(float(v), 2) for v in self.bbox_mm]
        if self.metric_mm is not None:
            val = float(self.metric_mm)
            self.metric_mm = round(val, 2) if math.isfinite(val) else None
        if self.details is None:
            self.details = {}

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "conflict_id": self.conflict_id,
            "validator_family": self.validator_family,
            "code": self.code,
            "severity": self.severity,
            "storey_id": self.storey_id,
            "element_ids": list(self.element_ids),
            "bbox_mm": list(self.bbox_mm) if self.bbox_mm is not None else None,
            "metric_mm": self.metric_mm,
            "message": self.message,
            "req_id": self.req_id,
            "resolved": bool(self.resolved),
            "resolution": dict(self.resolution) if isinstance(self.resolution, dict) else self.resolution,
        }
        if self.details:
            out["details"] = dict(self.details)
            for k, v in self.details.items():
                if k not in out:
                    out[k] = v
        return out


def _extract_patch_updates(patch: dict[str, Any]) -> tuple[str, dict[str, Any], str | None]:
    """Normalize supported patch dict layouts into `(element_id, updates_dict, provenance_note)`."""
    if not isinstance(patch, dict):
        raise ValueError("Each patch entry must be a dict")
    element_id = str(patch.get("element_id") or "").strip()
    note = patch.get("provenance_note") or patch.get("note")
    note_str = str(note).strip() if note else None

    if "updates" in patch:
        raw_updates = patch["updates"]
        if not isinstance(raw_updates, dict):
            raise ValueError("Patch 'updates' must be a dict")
        updates = dict(raw_updates)
    elif "field" in patch and "value" in patch:
        updates = {str(patch["field"]): patch["value"]}
    else:
        updates = {k: v for k, v in patch.items() if k not in _PATCH_META_KEYS}
    return element_id, updates, note_str


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, (int, float)):
        return math.isfinite(float(val))
    return False


def is_opening_default_sill(opening: dict[str, Any]) -> bool:
    """Return True if an opening's sill height relies on an unverified default (e.g. default 900 mm)."""
    if not isinstance(opening, dict):
        return False
    if opening.get("ifc_class") == "IfcCurtainWall":
        return False
    cat = str(opening.get("category") or "").lower()
    if cat not in {"window", "door"} and opening.get("ifc_class") not in {"IfcWindow", "IfcDoor"}:
        return False
    prov = opening.get("provenance") if isinstance(opening.get("provenance"), dict) else {}
    fe = prov.get("field_evidence") if isinstance(prov.get("field_evidence"), dict) else {}
    sill_fe = fe.get("sill_height_mm") if isinstance(fe.get("sill_height_mm"), dict) else {}
    if sill_fe:
        if str(sill_fe.get("status") or "") == "unknown_default":
            return True
        if str(sill_fe.get("source") or "") == "default_900":
            return True
        return False
    fb_list = list(opening.get("fallback_reasons") or []) + list(prov.get("fallback_reasons") or [])
    if "opening_sill_default_900" in fb_list:
        return True
    if str(prov.get("fallback_reason") or "") == "opening_sill_default_900":
        return True
    return False


def is_opening_inferred_or_default_sill(el: dict[str, Any]) -> bool:
    """Return True for unverified default sills OR T2/inferred full-height / high-window sills."""
    if is_opening_default_sill(el):
        return True
    if not isinstance(el, dict):
        return False
    if el.get("ifc_class") == "IfcCurtainWall":
        return False
    cat = str(el.get("category") or "").lower()
    if cat not in {"window", "door"} and el.get("ifc_class") not in {"IfcWindow", "IfcDoor"}:
        return False
    prov = el.get("provenance") if isinstance(el.get("provenance"), dict) else {}
    fe = prov.get("field_evidence") if isinstance(prov.get("field_evidence"), dict) else {}
    sill_fe = fe.get("sill_height_mm") if isinstance(fe.get("sill_height_mm"), dict) else {}
    if not sill_fe:
        return False
    source = str(sill_fe.get("source") or "")
    status = str(sill_fe.get("status") or "")
    tier = str(sill_fe.get("tier") or "")
    if source in INFERRED_SILL_SOURCES and (status == "inferred" or tier == "T2"):
        return True
    return False


def _extract_opening_xy_and_bbox(
    opening: dict[str, Any],
) -> tuple[tuple[float, float] | None, list[float] | None]:
    """Extract opening `(cx, cy)` and XY bbox `[x0, y0, x1, y1]` from `center_mm` / polygon."""
    center: tuple[float, float] | None = None
    raw_c = opening.get("center_mm")
    if isinstance(raw_c, (list, tuple)) and len(raw_c) >= 2:
        if _is_finite_number(raw_c[0]) and _is_finite_number(raw_c[1]):
            center = (float(raw_c[0]), float(raw_c[1]))

    bbox: list[float] | None = None
    prof = opening.get("void_profile_mm") or opening.get("profile_mm") or []
    if isinstance(prof, (list, tuple)) and len(prof) >= 3:
        try:
            pg = Polygon(prof)
            if not pg.is_valid:
                pg = pg.buffer(0)
            if pg.geom_type == "Polygon" and not pg.is_empty:
                b = pg.bounds
                bbox = [round(b[0], 2), round(b[1], 2), round(b[2], 2), round(b[3], 2)]
                if center is None:
                    c = pg.centroid
                    center = (float(c.x), float(c.y))
        except Exception:
            pass
    return center, bbox


def _extract_opening_center_and_angle(
    opening: dict[str, Any],
    host_wall: dict[str, Any] | None = None,
) -> tuple[tuple[float, float] | None, float | None]:
    """Extract opening center `(cx, cy)` and tangent `angle_rad` from opening or host wall."""
    center: tuple[float, float] | None = None
    raw_c = opening.get("center_mm")
    if isinstance(raw_c, (list, tuple)) and len(raw_c) >= 2:
        if _is_finite_number(raw_c[0]) and _is_finite_number(raw_c[1]):
            center = (float(raw_c[0]), float(raw_c[1]))

    ang: float | None = None
    if _is_finite_number(opening.get("angle_rad")):
        ang = float(opening["angle_rad"])

    if center is None or ang is None:
        prof = opening.get("void_profile_mm") or opening.get("profile_mm") or []
        if isinstance(prof, (list, tuple)) and len(prof) >= 3:
            try:
                pg = Polygon(prof)
                if not pg.is_valid:
                    pg = pg.buffer(0)
                if pg.geom_type == "Polygon" and not pg.is_empty and pg.area > 0.0:
                    if center is None:
                        c = pg.centroid
                        center = (float(c.x), float(c.y))
                    if ang is None:
                        mrr = pg.minimum_rotated_rectangle
                        cs = list(mrr.exterior.coords)
                        if len(cs) >= 5:
                            e1 = math.hypot(cs[1][0] - cs[0][0], cs[1][1] - cs[0][1])
                            e2 = math.hypot(cs[2][0] - cs[1][0], cs[2][1] - cs[1][1])
                            if e1 >= e2:
                                ang = math.atan2(cs[1][1] - cs[0][1], cs[1][0] - cs[0][0])
                            else:
                                ang = math.atan2(cs[2][1] - cs[1][1], cs[2][0] - cs[1][0])
            except Exception:
                pass

    if ang is None and isinstance(host_wall, dict):
        cl = host_wall.get("centerline_mm")
        if isinstance(cl, (list, tuple)) and len(cl) == 2:
            try:
                dx = float(cl[1][0]) - float(cl[0][0])
                dy = float(cl[1][1]) - float(cl[0][1])
                if math.hypot(dx, dy) > 1.0:
                    ang = math.atan2(dy, dx)
            except (TypeError, ValueError, IndexError):
                pass
    return center, ang


def _normal_to_orientation_bucket(nx: float, ny: float) -> str:
    deg = math.degrees(math.atan2(ny, nx))
    if -22.5 <= deg <= 22.5:
        return "E"
    if 67.5 <= deg <= 112.5:
        return "N"
    if deg >= 157.5 or deg <= -157.5:
        return "W"
    if -112.5 <= deg <= -67.5:
        return "S"
    return "OBLIQUE"


def _build_storey_wall_spatial_index(storey_walls: list[dict[str, Any]]) -> dict[str, Any]:
    """Pre-build per-storey wall lookup, polygons, STRtree, and envelope center for O(log M) grouping."""
    wall_by_id: dict[str, dict[str, Any]] = {}
    wall_ids: list[str] = []
    wall_polys: list[Polygon] = []
    all_pts: list[tuple[float, float]] = []

    for w in storey_walls:
        if not isinstance(w, dict):
            continue
        wid = str(w.get("element_id") or "")
        if wid:
            wall_by_id[wid] = w
        prof = w.get("profile_mm") or []
        if isinstance(prof, (list, tuple)) and len(prof) >= 3:
            try:
                pg = Polygon(prof)
                if not pg.is_valid:
                    pg = pg.buffer(0)
                if pg.geom_type == "Polygon" and not pg.is_empty and pg.area > 0.0:
                    wall_ids.append(wid)
                    wall_polys.append(pg)
                    minx, miny, maxx, maxy = pg.bounds
                    all_pts.extend([(minx, miny), (maxx, miny), (maxx, maxy), (minx, maxy)])
                    continue
            except Exception:
                pass
        cl = w.get("centerline_mm")
        if isinstance(cl, (list, tuple)) and len(cl) == 2:
            try:
                p0 = (float(cl[0][0]), float(cl[0][1]))
                p1 = (float(cl[1][0]), float(cl[1][1]))
                raw_t = w.get("thickness_mm")
                thick = float(raw_t) if _is_finite_number(raw_t) and float(raw_t) > 0.0 else 200.0
                ln = LineString([p0, p1]).buffer(max(50.0, 0.5 * thick), cap_style=2)
                if ln.geom_type == "Polygon" and not ln.is_empty:
                    wall_ids.append(wid)
                    wall_polys.append(ln)
                    all_pts.extend([p0, p1])
            except Exception:
                pass

    bldg_cx = bldg_cy = 0.0
    max_span = 20000.0
    if all_pts:
        xs = [p[0] for p in all_pts]
        ys = [p[1] for p in all_pts]
        minx, maxx = min(xs), max(xs)
        miny, maxy = min(ys), max(ys)
        bldg_cx = 0.5 * (minx + maxx)
        bldg_cy = 0.5 * (miny + maxy)
        max_span = max(5000.0, math.hypot(maxx - minx, maxy - miny) + 2000.0)

    return {
        "wall_by_id": wall_by_id,
        "wall_ids": wall_ids,
        "wall_polys": wall_polys,
        "wall_tree": STRtree(wall_polys) if wall_polys else None,
        "has_pts": bool(all_pts),
        "bldg_cx": bldg_cx,
        "bldg_cy": bldg_cy,
        "max_span": max_span,
    }


def build_opening_group_key(
    opening: dict[str, Any],
    walls_by_storey: dict[str, list[dict[str, Any]]] | list[dict[str, Any]] | None = None,
    *,
    _storey_index: dict[str, Any] | None = None,
) -> tuple[str, str, str, str]:
    """
    Construct strict propagation-boundary grouping key:
    `(storey_id, normalized_mark, orientation_bucket, enclosure_side)`

    - `orientation_bucket`: `"N" | "S" | "E" | "W" | "OBLIQUE"` derived from outward wall normal;
    - `enclosure_side`: `"exterior" | "interior"` derived from building wall enclosure geometry.
    Guarantees windows on different storeys, exterior vs interior walls, or different facade
    orientations are NEVER blindly grouped together for sill-height propagation.
    """
    sid = str(opening.get("storey_id") or "UNKNOWN").strip().upper() or "UNKNOWN"
    prov = opening.get("provenance") if isinstance(opening.get("provenance"), dict) else {}
    raw_mark = (
        opening.get("code")
        or prov.get("code")
        or opening.get("mark")
        or prov.get("mark")
        or ""
    )
    norm_mark = str(raw_mark).replace(" ", "").replace("\u3000", "").strip().upper() or "UNMARKED"

    if _storey_index is not None:
        sidx = _storey_index
    else:
        storey_walls: list[dict[str, Any]] = []
        if isinstance(walls_by_storey, dict):
            raw_w = walls_by_storey.get(opening.get("storey_id")) or walls_by_storey.get(sid) or []
            storey_walls = [w for w in raw_w if isinstance(w, dict)]
        elif isinstance(walls_by_storey, list):
            storey_walls = [
                w for w in walls_by_storey
                if isinstance(w, dict) and str(w.get("storey_id") or "").strip().upper() == sid
            ]
        sidx = _build_storey_wall_spatial_index(storey_walls)

    host_id = str(opening.get("host_id") or "")
    host_wall = sidx["wall_by_id"].get(host_id) if host_id else None
    center, ang = _extract_opening_center_and_angle(opening, host_wall=host_wall)

    wall_ids: list[str] = sidx["wall_ids"]
    wall_polys: list[Polygon] = sidx["wall_polys"]
    wall_tree = sidx["wall_tree"]
    has_pts = bool(sidx["has_pts"])
    bldg_cx = float(sidx["bldg_cx"])
    bldg_cy = float(sidx["bldg_cy"])
    max_span = float(sidx["max_span"])

    # 1. Orientation bucket from outward wall normal
    explicit_orient = str(opening.get("orientation") or opening.get("orientation_bucket") or "").strip().upper()
    out_normal: tuple[float, float] | None = None
    if ang is not None:
        n1 = (-math.sin(ang), math.cos(ang))
        n2 = (math.sin(ang), -math.cos(ang))
        if center is not None and has_pts:
            vx, vy = center[0] - bldg_cx, center[1] - bldg_cy
            dot1 = n1[0] * vx + n1[1] * vy
            dot2 = n2[0] * vx + n2[1] * vy
            if abs(dot1 - dot2) > 1e-3:
                out_normal = n1 if dot1 >= dot2 else n2
            else:
                out_normal = n1 if (n1[1] > 1e-6 or (abs(n1[1]) <= 1e-6 and n1[0] >= 0.0)) else n2
        else:
            out_normal = n1 if (n1[1] > 1e-6 or (abs(n1[1]) <= 1e-6 and n1[0] >= 0.0)) else n2

    if explicit_orient in {"N", "S", "E", "W", "OBLIQUE"}:
        orientation_bucket = explicit_orient
    elif out_normal is not None:
        orientation_bucket = _normal_to_orientation_bucket(out_normal[0], out_normal[1])
    else:
        orientation_bucket = "OBLIQUE"

    # 2. Enclosure side (`exterior` vs `interior`) via O(log M) STRtree ray query
    explicit_encl = str(opening.get("enclosure_side") or opening.get("exterior_hint") or "").strip().lower()
    if explicit_encl in {"exterior", "interior"}:
        enclosure_side = explicit_encl
    elif isinstance(opening.get("is_exterior"), bool):
        enclosure_side = "exterior" if opening["is_exterior"] else "interior"
    elif center is not None and out_normal is not None and wall_tree is not None:
        ox, oy = center
        nx, ny = out_normal
        raw_ht = opening.get("host_thickness_mm")
        if not (_is_finite_number(raw_ht) and float(raw_ht) > 0.0):
            raw_ht = opening.get("thickness_mm")
        host_thick = float(raw_ht) if (_is_finite_number(raw_ht) and float(raw_ht) > 0.0) else 200.0
        start_off = max(250.0, 0.5 * host_thick + 120.0)
        ray_pos = LineString([
            (ox + nx * start_off, oy + ny * start_off),
            (ox + nx * max_span, oy + ny * max_span),
        ])
        ray_neg = LineString([
            (ox - nx * start_off, oy - ny * start_off),
            (ox - nx * max_span, oy - ny * max_span),
        ])
        hit_pos = False
        for idx_hit in wall_tree.query(ray_pos):
            idx_i = int(idx_hit)
            if host_id and wall_ids[idx_i] == host_id:
                continue
            if ray_pos.intersects(wall_polys[idx_i]):
                hit_pos = True
                break
        hit_neg = False
        if hit_pos:
            for idx_hit in wall_tree.query(ray_neg):
                idx_i = int(idx_hit)
                if host_id and wall_ids[idx_i] == host_id:
                    continue
                if ray_neg.intersects(wall_polys[idx_i]):
                    hit_neg = True
                    break
        enclosure_side = "interior" if (hit_pos and hit_neg) else "exterior"
    else:
        enclosure_side = "exterior"

    return (sid, norm_mark, orientation_bucket, enclosure_side)


class RelationLedger:
    """
    Stateful truth-maintenance ledger managing prospective requirements `Q`,
    validation conflicts, dependency graph `D_i`, and transactional scope-guarded patches `Omega_i`.
    """

    def __init__(self) -> None:
        self.requirements: dict[str, RelationRequirement] = {}
        self.conflicts: list[ConflictItem] = []
        self.resolved_conflicts: list[ConflictItem] = []
        self.dependency_graph: dict[str, list[str]] = {}
        self.audit_log: list[dict[str, Any]] = []
        self.field_evidence_issues: list[dict[str, Any]] = []

    def register_requirement(self, req: RelationRequirement) -> RelationRequirement:
        """Register (or replace) a requirement and wire its upstream edges into `dependency_graph`."""
        forbidden_hit = sorted(req.authorized_scope & FORBIDDEN_GEOMETRY_FIELDS)
        if forbidden_hit:
            raise ScopeViolationError(
                f"Requirement {req.req_id} attempted forbidden geometry scope: {forbidden_hit}",
                req_id=req.req_id,
                field_name=forbidden_hit[0],
                reason=f"forbidden_geometry_scope:{','.join(forbidden_hit)}",
            )
        old_req = self.requirements.get(req.req_id)
        if old_req is not None:
            new_upstreams = set(req.depends_on)
            for old_up in old_req.depends_on:
                if old_up not in new_upstreams:
                    children = self.dependency_graph.get(old_up)
                    if children and req.req_id in children:
                        children.remove(req.req_id)
        self.requirements[req.req_id] = req
        self.dependency_graph.setdefault(req.req_id, [])
        for upstream_id in req.depends_on:
            children = self.dependency_graph.setdefault(upstream_id, [])
            if req.req_id not in children:
                children.append(req.req_id)
        return req

    def add_dependency(self, upstream_req_id: str, downstream_req_id: str) -> None:
        """Add an explicit `upstream -> downstream` edge in `D_i`."""
        up = str(upstream_req_id).strip()
        dn = str(downstream_req_id).strip()
        if not up or not dn or up == dn:
            return
        children = self.dependency_graph.setdefault(up, [])
        if dn not in children:
            children.append(dn)
        self.dependency_graph.setdefault(dn, [])
        if dn in self.requirements and up not in self.requirements[dn].depends_on:
            self.requirements[dn].depends_on.append(up)

    def add_conflict(self, conflict: ConflictItem) -> None:
        self.conflicts.append(conflict)

    def set_conflicts(self, conflicts: list[ConflictItem]) -> None:
        self.conflicts = list(conflicts)

    def record_resolved_conflict(self, conflict: ConflictItem) -> None:
        conflict.resolved = True
        self.resolved_conflicts.append(conflict)

    def enqueue_field_evidence_issues(
        self,
        elements: list[dict[str, Any]],
        *,
        walls_by_storey: dict[str, list[dict[str, Any]]] | None = None,
        include_inferred_sills: bool = True,
        revision_scopes: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Scan elements for unverified field-level evidence:
        - windows/doors with `unknown_default` / `opening_sill_default_900` (`OPENING_SILL_DEFAULT`);
        - when `include_inferred_sills=True`, `code_full_height_rule` / `code_high_window_rule`
          (`T2/inferred`) openings in pure `OPENING_SILL_INFERRED` groups;
        - when `revision_scopes` is provided, per-window `REVISION_SCOPE_REVIEW` issues isolated
          strictly to `scope_floors - retains_floors` and optional `axis_bbox_xy_mm` / `target_codes`.
        """
        wbs: dict[str, list[dict[str, Any]]] = {}
        if walls_by_storey is not None:
            for k, v in walls_by_storey.items():
                wbs[str(k)] = list(v or [])
        else:
            for el in elements or []:
                if isinstance(el, dict) and str(el.get("category") or "") == "wall":
                    wbs.setdefault(str(el.get("storey_id") or ""), []).append(el)

        storey_index_cache: dict[str, dict[str, Any]] = {}
        grouped: dict[tuple[tuple[str, str, str, str], str], list[dict[str, Any]]] = defaultdict(list)
        for el in elements or []:
            if not isinstance(el, dict):
                continue
            if is_opening_default_sill(el):
                bucket_status = "unknown_default"
            elif include_inferred_sills and is_opening_inferred_or_default_sill(el):
                bucket_status = "inferred"
            else:
                continue
            raw_sid = str(el.get("storey_id") or "")
            sid_key = raw_sid.strip().upper() or "UNKNOWN"
            if sid_key not in storey_index_cache:
                s_walls = wbs.get(raw_sid) or wbs.get(sid_key) or []
                storey_index_cache[sid_key] = _build_storey_wall_spatial_index(s_walls)
            gkey = build_opening_group_key(el, wbs, _storey_index=storey_index_cache[sid_key])
            grouped[(gkey, bucket_status)].append(el)

        existing_issue_ids = {
            str(it.get("issue_id") or "") for it in self.field_evidence_issues if isinstance(it, dict)
        }
        existing_conflict_ids = {c.conflict_id for c in self.conflicts}

        issues_out: list[dict[str, Any]] = []
        for gkey, bucket_status in sorted(grouped.keys()):
            sid, norm_mark, orient, encl = gkey
            members = grouped[(gkey, bucket_status)]
            eids = sorted(str(m.get("element_id") or "") for m in members if m.get("element_id"))
            sill_vals: list[float] = []
            bboxes: list[tuple[float, float, float, float]] = []
            sill_sources: set[str] = set()
            for m in members:
                prov = m.get("provenance") if isinstance(m.get("provenance"), dict) else {}
                fe = prov.get("field_evidence") if isinstance(prov.get("field_evidence"), dict) else {}
                sill_fe = fe.get("sill_height_mm") if isinstance(fe.get("sill_height_mm"), dict) else {}
                if sill_fe.get("source"):
                    sill_sources.add(str(sill_fe["source"]))
                sv = sill_fe.get("value") if sill_fe.get("value") is not None else m.get("sill_mm")
                if _is_finite_number(sv):
                    sill_vals.append(float(sv))
                prof = m.get("void_profile_mm") or m.get("profile_mm") or []
                if isinstance(prof, (list, tuple)) and len(prof) >= 3:
                    try:
                        pg = Polygon(prof)
                        if pg.is_valid and not pg.is_empty:
                            bboxes.append(pg.bounds)
                    except Exception:
                        pass
            if sill_vals:
                cur_sill: float | None = round(sill_vals[0], 2)
            elif bucket_status == "unknown_default":
                cur_sill = 900.0
            else:
                cur_sill = None
            group_bbox = (
                [
                    round(min(b[0] for b in bboxes), 2),
                    round(min(b[1] for b in bboxes), 2),
                    round(max(b[2] for b in bboxes), 2),
                    round(max(b[3] for b in bboxes), 2),
                ]
                if bboxes
                else None
            )

            if bucket_status == "unknown_default":
                code = "OPENING_SILL_DEFAULT"
                issue_id = f"OPENING_SILL_DEFAULT-{sid}-{norm_mark}-{orient}-{encl}"
                req_id = f"REQ-SILL-{sid}-{norm_mark}-{orient}-{encl}"
                msg = (
                    f"Group ({sid}, {norm_mark}, {orient}, {encl}) has {len(eids)} window(s) "
                    f"using unverified default sill height ({cur_sill:.0f} mm)"
                )
            else:
                code = "OPENING_SILL_INFERRED"
                issue_id = f"OPENING_SILL_INFERRED-{sid}-{norm_mark}-{orient}-{encl}"
                req_id = f"REQ-SILL-INF-{sid}-{norm_mark}-{orient}-{encl}"
                sill_label = f"{cur_sill:.0f} mm" if cur_sill is not None else "unknown"
                msg = (
                    f"Group ({sid}, {norm_mark}, {orient}, {encl}) has {len(eids)} window(s) "
                    f"using inferred sill rule {sorted(sill_sources)} ({sill_label})"
                )

            issue_doc: dict[str, Any] = {
                "issue_id": issue_id,
                "code": code,
                "storey_id": sid,
                "group_key": [sid, norm_mark, orient, encl],
                "affected_element_ids": eids,
                "field": "sill_height_mm",
                "current_value_mm": cur_sill,
                "evidence_status": bucket_status,
                "bbox_mm": group_bbox,
                "count": len(eids),
                "req_id": req_id,
            }
            if bucket_status == "inferred":
                issue_doc["sources"] = sorted(sill_sources)
            issues_out.append(issue_doc)
            if issue_id not in existing_issue_ids:
                self.field_evidence_issues.append(issue_doc)
                existing_issue_ids.add(issue_id)

            req_evidence: dict[str, Any] = {
                "issue_id": issue_id,
                "group_key": [sid, norm_mark, orient, encl],
                "current_value_mm": cur_sill,
                "evidence_status": bucket_status,
            }
            if bucket_status == "inferred":
                req_evidence["sources"] = sorted(sill_sources)
            self.register_requirement(
                RelationRequirement(
                    req_id=req_id,
                    kind="opening_sill_verify",
                    status="pending",
                    authorized_scope={"sill_mm", "sill_height_mm", "z_bottom_mm", "z_top_mm"},
                    depends_on=[],
                    target_element_ids=list(eids),
                    evidence=req_evidence,
                )
            )

            conflict_id = f"C_anno-{issue_id}"
            if conflict_id not in existing_conflict_ids:
                details: dict[str, Any] = {
                    "issue_id": issue_id,
                    "group_key": [sid, norm_mark, orient, encl],
                    "affected_element_ids": eids,
                    "field": "sill_height_mm",
                    "current_value_mm": cur_sill,
                    "evidence_status": bucket_status,
                }
                if bucket_status == "inferred":
                    details["sources"] = sorted(sill_sources)
                self.conflicts.append(
                    ConflictItem(
                        conflict_id=conflict_id,
                        validator_family="C_anno",
                        code=code,
                        severity="MEDIUM",
                        storey_id=sid,
                        element_ids=eids,
                        bbox_mm=group_bbox,
                        metric_mm=cur_sill,
                        message=msg,
                        req_id=req_id,
                        details=details,
                    )
                )
                existing_conflict_ids.add(conflict_id)

        # Revision-scope per-window review issues (strictly excluding retained floors).
        for rev in revision_scopes or []:
            if not isinstance(rev, dict):
                continue
            rev_id = str(rev.get("revision_id") or "REV").strip() or "REV"
            scope_floors = {
                str(f).strip().upper()
                for f in (rev.get("scope_floors") or [])
                if str(f).strip()
            }
            retains_raw = list(rev.get("retains_floors") or [])
            retains_scope = rev.get("retains_scope")
            if isinstance(retains_scope, dict):
                retains_raw.extend(retains_scope.get("floors") or [])
            retains_floors = {
                str(f).strip().upper()
                for f in retains_raw
                if str(f).strip()
            }
            effective_floors = scope_floors - retains_floors
            if not effective_floors:
                continue

            raw_bbox = rev.get("axis_bbox_xy_mm")
            axis_bbox: tuple[float, float, float, float] | None = None
            if raw_bbox is not None:
                if (
                    not isinstance(raw_bbox, (list, tuple))
                    or len(raw_bbox) != 4
                    or not all(_is_finite_number(v) for v in raw_bbox)
                ):
                    continue
                bx0, by0, bx1, by1 = (float(v) for v in raw_bbox)
                if bx0 >= bx1 or by0 >= by1:
                    continue
                axis_bbox = (bx0, by0, bx1, by1)

            raw_codes = rev.get("target_codes")
            target_codes: set[str] | None = None
            if raw_codes is not None:
                target_codes = {
                    str(c).replace(" ", "").replace("\u3000", "").strip().upper()
                    for c in raw_codes
                    if str(c).strip()
                }
            # Explicit empty target_codes=[] means match NONE.
            if target_codes is not None and not target_codes:
                continue

            allow_full_storey = bool(rev.get("allow_full_storey", False))
            if axis_bbox is None and not target_codes and not allow_full_storey:
                continue

            for el in elements or []:
                if not isinstance(el, dict):
                    continue
                if el.get("ifc_class") == "IfcCurtainWall":
                    continue
                cat = str(el.get("category") or "").lower()
                if cat != "window" and el.get("ifc_class") != "IfcWindow":
                    continue
                eid = str(el.get("element_id") or "").strip()
                if not eid:
                    continue
                sid = str(el.get("storey_id") or "").strip().upper()
                if sid not in effective_floors:
                    continue

                prov = el.get("provenance") if isinstance(el.get("provenance"), dict) else {}
                raw_mark = el.get("code") or prov.get("code") or el.get("mark") or prov.get("mark") or ""
                norm_mark = str(raw_mark).replace(" ", "").replace("\u3000", "").strip().upper()
                if target_codes is not None and norm_mark not in target_codes:
                    continue

                center, poly_bbox = _extract_opening_xy_and_bbox(el)
                if axis_bbox is not None:
                    if center is None:
                        continue
                    bx0, by0, bx1, by1 = axis_bbox
                    if not (bx0 <= center[0] <= bx1 and by0 <= center[1] <= by1):
                        continue

                fe = prov.get("field_evidence") if isinstance(prov.get("field_evidence"), dict) else {}
                sill_fe = fe.get("sill_height_mm") if isinstance(fe.get("sill_height_mm"), dict) else {}
                sv = sill_fe.get("value") if sill_fe.get("value") is not None else el.get("sill_mm")
                cur_sill = round(float(sv), 2) if _is_finite_number(sv) else None
                cur_status = str(
                    sill_fe.get("status")
                    or ("unknown_default" if is_opening_default_sill(el) else "unverified")
                )
                eff_bbox = poly_bbox if poly_bbox is not None else (
                    [round(v, 2) for v in axis_bbox] if axis_bbox is not None else None
                )

                issue_id = f"REVISION_SCOPE_REVIEW-{rev_id}-{sid}-{eid}"
                req_id = f"REQ-REV-{rev_id}-{sid}-{eid}"
                issue_doc = {
                    "issue_id": issue_id,
                    "code": "REVISION_SCOPE_REVIEW",
                    "revision_id": rev_id,
                    "storey_id": sid,
                    "affected_element_ids": [eid],
                    "mark": norm_mark or "UNMARKED",
                    "field": "sill_height_mm",
                    "current_value_mm": cur_sill,
                    "evidence_status": cur_status,
                    "bbox_mm": eff_bbox,
                    "count": 1,
                    "req_id": req_id,
                }
                issues_out.append(issue_doc)
                if issue_id not in existing_issue_ids:
                    self.field_evidence_issues.append(issue_doc)
                    existing_issue_ids.add(issue_id)

                self.register_requirement(
                    RelationRequirement(
                        req_id=req_id,
                        kind="revision_scope_verify",
                        status="pending",
                        authorized_scope={"sill_mm", "sill_height_mm", "z_bottom_mm", "z_top_mm"},
                        depends_on=[],
                        target_element_ids=[eid],
                        evidence={
                            "issue_id": issue_id,
                            "revision_id": rev_id,
                            "storey_id": sid,
                            "mark": norm_mark or "UNMARKED",
                            "current_value_mm": cur_sill,
                            "evidence_status": cur_status,
                            "bbox_mm": eff_bbox,
                        },
                    )
                )

                conflict_id = f"C_anno-{issue_id}"
                if conflict_id not in existing_conflict_ids:
                    self.conflicts.append(
                        ConflictItem(
                            conflict_id=conflict_id,
                            validator_family="C_anno",
                            code="REVISION_SCOPE_REVIEW",
                            severity="HIGH",
                            storey_id=sid,
                            element_ids=[eid],
                            bbox_mm=eff_bbox,
                            metric_mm=cur_sill,
                            message=(
                                f"Window {eid} ({norm_mark or 'UNMARKED'}) on {sid} falls inside "
                                f"revision {rev_id} scope and requires scoped verification"
                            ),
                            req_id=req_id,
                            details={
                                "issue_id": issue_id,
                                "revision_id": rev_id,
                                "affected_element_ids": [eid],
                                "mark": norm_mark or "UNMARKED",
                                "field": "sill_height_mm",
                                "current_value_mm": cur_sill,
                                "evidence_status": cur_status,
                            },
                        )
                    )
                    existing_conflict_ids.add(conflict_id)

        return issues_out

    def get_downstream_dependents(self, req_id: str) -> list[str]:
        """Return all transitive downstream dependent req_ids in `D_i` (cycle-safe BFS)."""
        visited: set[str] = {req_id}
        order: list[str] = []
        queue: deque[str] = deque(self.dependency_graph.get(req_id, []))
        while queue:
            cur = queue.popleft()
            if cur in visited:
                continue
            visited.add(cur)
            order.append(cur)
            for nxt in self.dependency_graph.get(cur, []):
                if nxt not in visited:
                    queue.append(nxt)
        return order

    def invalidate_dependents(self, req_id: str) -> list[str]:
        """Flip all transitive downstream dependent requirements in `D_i` back to `'pending'`."""
        invalidated: list[str] = []
        for dep_id in self.get_downstream_dependents(req_id):
            dep_req = self.requirements.get(dep_id)
            if dep_req is not None:
                dep_req.status = "pending"
                invalidated.append(dep_id)
        return invalidated

    def _reject_patch(
        self,
        req_id: str,
        patches: list[dict[str, Any]],
        reason: str,
        *,
        element_id: str | None = None,
        field_name: str | None = None,
        raise_on_violation: bool = True,
    ) -> dict[str, Any]:
        self.audit_log.append({
            "action": "patch_rejected",
            "req_id": req_id,
            "element_id": element_id,
            "field": field_name,
            "reason": reason,
            "patch_count": len(patches) if isinstance(patches, list) else 0,
        })
        if raise_on_violation:
            raise ScopeViolationError(
                f"Patch rejected for {req_id}: {reason}",
                req_id=req_id,
                element_id=element_id,
                field_name=field_name,
                reason=reason,
            )
        return {
            "applied": False,
            "req_id": req_id,
            "rejected_reason": reason,
            "mutated_elements": [],
            "changes": [],
            "invalidated_req_ids": [],
        }

    def apply_scoped_patch(
        self,
        req_id: str,
        elements_by_id: dict[str, dict[str, Any]],
        patches: list[dict[str, Any]],
        *,
        raise_on_violation: bool = True,
    ) -> dict[str, Any]:
        """
        Transactionally validate and apply non-geometric attribute patches within `Omega_i`.

        Two-phase execution:
        1. Validate EVERY patch against `FORBIDDEN_GEOMETRY_FIELDS`, `req.authorized_scope`,
           `req.target_element_ids`, numeric finiteness, positive dimensions, and strict
           `z_top_mm > z_bottom_mm` consistency BEFORE mutating a single field.
           Any violation rejects the ENTIRE batch atomically, leaving `elements_by_id` untouched.
        2. Apply all validated updates (automatically updating a beam's `z_bottom_mm` when
           `section_h_mm` / `height_mm` changes while preserving `z_top_mm`, provided
           `z_bottom_mm` is in `req.authorized_scope`), mark `req_id` as `"satisfied"`,
           and transitively invalidate downstream dependents in `D_i` back to `"pending"`.
        """
        req = self.requirements.get(req_id)
        if req is None:
            return self._reject_patch(
                req_id, patches, f"unknown_requirement:{req_id}", raise_on_violation=raise_on_violation
            )
        if not isinstance(patches, list) or not patches:
            return self._reject_patch(
                req_id, patches, "empty_or_invalid_patches", raise_on_violation=raise_on_violation
            )

        # Phase 1: Full pre-flight validation (zero mutation allowed in Phase 1).
        prepared: list[tuple[str, dict[str, Any], str | None]] = []
        # Track cumulative projected Z state per element in case multiple patches touch the same element.
        projected_state: dict[str, dict[str, Any]] = {}

        for patch in patches:
            try:
                element_id, updates, note_str = _extract_patch_updates(patch)
            except ValueError as exc:
                return self._reject_patch(
                    req_id, patches, f"malformed_patch:{exc}", raise_on_violation=raise_on_violation
                )

            if not element_id:
                return self._reject_patch(
                    req_id, patches, "missing_element_id", raise_on_violation=raise_on_violation
                )
            if not req.target_element_ids or element_id not in req.target_element_ids:
                reason = (
                    f"empty_target_element_scope:{element_id}"
                    if not req.target_element_ids
                    else f"unauthorized_target_element:{element_id}"
                )
                return self._reject_patch(
                    req_id,
                    patches,
                    reason,
                    element_id=element_id,
                    raise_on_violation=raise_on_violation,
                )
            if element_id not in elements_by_id:
                return self._reject_patch(
                    req_id,
                    patches,
                    f"unknown_element_id:{element_id}",
                    element_id=element_id,
                    raise_on_violation=raise_on_violation,
                )
            if not updates:
                return self._reject_patch(
                    req_id,
                    patches,
                    f"empty_patch_updates:{element_id}",
                    element_id=element_id,
                    raise_on_violation=raise_on_violation,
                )

            el = elements_by_id[element_id]
            proj = projected_state.setdefault(
                element_id,
                {
                    "z_bottom_mm": el.get("z_bottom_mm"),
                    "z_top_mm": el.get("z_top_mm"),
                    "category": el.get("category"),
                },
            )

            normalized_updates: dict[str, Any] = {}
            for field_name, new_val in updates.items():
                if field_name in FORBIDDEN_GEOMETRY_FIELDS:
                    return self._reject_patch(
                        req_id,
                        patches,
                        f"forbidden_geometry_field:{field_name}",
                        element_id=element_id,
                        field_name=field_name,
                        raise_on_violation=raise_on_violation,
                    )
                if field_name not in req.authorized_scope:
                    return self._reject_patch(
                        req_id,
                        patches,
                        f"unauthorized_scope_field:{field_name}",
                        element_id=element_id,
                        field_name=field_name,
                        raise_on_violation=raise_on_violation,
                    )
                # Reject non-finite numbers and non-positive section dimensions.
                if isinstance(new_val, (int, float)) and not isinstance(new_val, bool):
                    if not math.isfinite(float(new_val)):
                        return self._reject_patch(
                            req_id,
                            patches,
                            f"non_finite_value:{field_name}={new_val}",
                            element_id=element_id,
                            field_name=field_name,
                            raise_on_violation=raise_on_violation,
                        )
                    if field_name in _POSITIVE_DIMENSION_FIELDS and float(new_val) <= 0.0:
                        return self._reject_patch(
                            req_id,
                            patches,
                            f"non_positive_dimension:{field_name}={new_val}",
                            element_id=element_id,
                            field_name=field_name,
                            raise_on_violation=raise_on_violation,
                        )
                    normalized_updates[field_name] = round(float(new_val), 4)
                elif field_name in _NUMERIC_REQUIRED_FIELDS:
                    return self._reject_patch(
                        req_id,
                        patches,
                        f"invalid_numeric_value:{field_name}={new_val!r}",
                        element_id=element_id,
                        field_name=field_name,
                        raise_on_violation=raise_on_violation,
                    )
                else:
                    normalized_updates[field_name] = new_val

            # Beam section height coupling: updating `section_h_mm` or `height_mm`
            # automatically preserves `z_top_mm` and updates `z_bottom_mm = z_top_mm - h_mm`
            # whenever `z_bottom_mm` is authorized in Omega_i and not explicitly specified.
            coupled_h: float | None = None
            if "section_h_mm" in normalized_updates:
                coupled_h = float(normalized_updates["section_h_mm"])
                if "height_mm" in req.authorized_scope and "height_mm" in el and "height_mm" not in normalized_updates:
                    normalized_updates["height_mm"] = round(coupled_h, 4)
            elif "height_mm" in normalized_updates:
                coupled_h = float(normalized_updates["height_mm"])
                if (
                    "section_h_mm" in req.authorized_scope
                    and "section_h_mm" in el
                    and "section_h_mm" not in normalized_updates
                ):
                    normalized_updates["section_h_mm"] = round(coupled_h, 4)

            if "z_top_mm" in normalized_updates:
                proj["z_top_mm"] = float(normalized_updates["z_top_mm"])
            if "z_bottom_mm" in normalized_updates:
                proj["z_bottom_mm"] = float(normalized_updates["z_bottom_mm"])
            elif (
                coupled_h is not None
                and proj.get("z_top_mm") is not None
                and _is_finite_number(proj.get("z_top_mm"))
                and "z_bottom_mm" in req.authorized_scope
                and str(proj.get("category") or "") == "beam"
            ):
                derived_zb = round(float(proj["z_top_mm"]) - coupled_h, 2)
                normalized_updates["z_bottom_mm"] = derived_zb
                proj["z_bottom_mm"] = derived_zb

            zt = proj.get("z_top_mm")
            zb = proj.get("z_bottom_mm")
            if zt is not None and zb is not None:
                if not (_is_finite_number(zt) and _is_finite_number(zb)) or float(zt) <= float(zb):
                    return self._reject_patch(
                        req_id,
                        patches,
                        f"inverted_z_extent:z_top_mm={zt}<=z_bottom_mm={zb}",
                        element_id=element_id,
                        field_name="z_top_mm",
                        raise_on_violation=raise_on_violation,
                    )

            prepared.append((element_id, normalized_updates, note_str))

        # Phase 2: Atomic commit + provenance audit + D_i dependency invalidation.
        changes: list[dict[str, Any]] = []
        mutated_ids: list[str] = []
        for element_id, normalized_updates, note_str in prepared:
            el = elements_by_id[element_id]
            el_changes: dict[str, dict[str, Any]] = {}
            for field_name, new_val in normalized_updates.items():
                old_val = el.get(field_name)
                el[field_name] = new_val
                el_changes[field_name] = {"before": old_val, "after": new_val}
            if note_str:
                prov = el.setdefault("provenance", {})
                if isinstance(prov, dict):
                    notes = prov.setdefault("agent_notes", [])
                    if isinstance(notes, list) and note_str not in notes:
                        notes.append(note_str)
            changes.append({"element_id": element_id, "fields": el_changes, "note": note_str})
            if element_id not in mutated_ids:
                mutated_ids.append(element_id)

        req.status = "satisfied"
        invalidated = self.invalidate_dependents(req_id)
        self.audit_log.append({
            "action": "patch_applied",
            "req_id": req_id,
            "mutated_elements": mutated_ids,
            "changes": changes,
            "invalidated_req_ids": invalidated,
        })
        return {
            "applied": True,
            "req_id": req_id,
            "rejected_reason": None,
            "mutated_elements": mutated_ids,
            "changes": changes,
            "invalidated_req_ids": invalidated,
        }

    def to_dict(self) -> dict[str, Any]:
        """Produce JSON-serializable report suitable for `relation_ledger.json`."""
        req_status_counts = Counter(r.status for r in self.requirements.values())
        open_conflicts = [c for c in self.conflicts if not c.resolved]
        conflict_by_family = Counter(c.validator_family for c in open_conflicts)
        conflict_by_severity = Counter(c.severity for c in open_conflicts)
        applied_count = sum(1 for a in self.audit_log if a.get("action") == "patch_applied")
        rejected_count = sum(1 for a in self.audit_log if a.get("action") == "patch_rejected")

        return {
            "summary": {
                "requirement_count": len(self.requirements),
                "requirements_by_status": dict(req_status_counts),
                "open_conflict_count": len(open_conflicts),
                "resolved_conflict_count": len(self.resolved_conflicts),
                "open_conflicts_by_family": dict(conflict_by_family),
                "open_conflicts_by_severity": dict(conflict_by_severity),
                "patches_applied": applied_count,
                "patches_rejected": rejected_count,
                "field_evidence_issue_count": len(self.field_evidence_issues),
            },
            "requirements": {
                rid: req.to_dict() for rid, req in sorted(self.requirements.items())
            },
            "dependency_graph": {
                k: list(v) for k, v in sorted(self.dependency_graph.items())
            },
            "conflicts": [c.to_dict() for c in self.conflicts],
            "resolved_conflicts": [c.to_dict() for c in self.resolved_conflicts],
            "field_evidence_issues": list(self.field_evidence_issues),
            "audit_log": list(self.audit_log),
        }
