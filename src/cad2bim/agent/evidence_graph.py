# -*- coding: utf-8 -*-
"""
Structured 6-entity evidence graph, cycle-safe wall-split lineage resolver,
read-only spatial bbox query, and read-only host audit wrapper around
`cad2bim.geo.host_relink` (strictly read-only import; zero mutation).
"""

from __future__ import annotations

from collections import Counter, deque
from copy import deepcopy
from hashlib import sha256
import json
import math
from typing import Any, Callable

import numpy as np
from shapely.geometry import Polygon

from cad2bim.geo.host_relink import check_faces as _check_faces
from cad2bim.geo.host_relink import double_leaf_span as _double_leaf_span
from cad2bim.geo.host_relink import outline as _wall_outline
from cad2bim.geo.host_relink import restore_hosts as _restore_hosts

_SECRET_KEY_TOKENS: frozenset[str] = frozenset({
    "api_key",
    "apikey",
    "password",
    "authorization",
    "access_token",
    "client_secret",
    "secret_key",
})

_SAMPLE_TRACE_LIMIT = 20
_SAMPLE_STATUS_PRIORITY = {
    "relink": 0,
    "held": 1,
    "preserve_touching": 2,
    "verified": 3,
}


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, (int, float)):
        return math.isfinite(float(val))
    return False


def _scrub_str(value: str) -> str:
    if not value:
        return value
    from cad2bim.agent.disambiguator import scrub_secrets

    return scrub_secrets(value)


def _sanitize_json(value: Any, *, _depth: int = 0) -> Any:
    """Convert nested containers into strict JSON-serializable data without secrets or raw DXF objects."""
    if _depth > 16:
        return None
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return _scrub_str(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v, _depth=_depth + 1) for v in value]
    if isinstance(value, (set, frozenset)):
        items = [_sanitize_json(v, _depth=_depth + 1) for v in value]
        return sorted(items, key=lambda x: str(x))
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            sk = str(k)
            if sk.lower() in _SECRET_KEY_TOKENS:
                out[sk] = "***REDACTED***"
            else:
                out[sk] = _sanitize_json(v, _depth=_depth + 1)
        return out
    # Handle numpy-like numeric scalars gracefully without importing numpy.
    item_fn = getattr(value, "item", None)
    if callable(item_fn):
        try:
            scalar = item_fn()
            if scalar is not value:
                return _sanitize_json(scalar, _depth=_depth + 1)
        except Exception:
            pass
    return f"<non-serializable:{type(value).__name__}>"


def _normalize_bbox_xyz(raw_bbox: Any) -> tuple[float, float, float, float, float, float] | None:
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 6:
        return None
    if not all(_is_finite_number(v) for v in raw_bbox):
        return None
    x0, y0, z0, x1, y1, z1 = (float(v) for v in raw_bbox)
    return (min(x0, x1), min(y0, y1), min(z0, z1), max(x0, x1), max(y0, y1), max(z0, z1))


def _safe_polygon(points: Any) -> Polygon | None:
    if not isinstance(points, (list, tuple)) or len(points) < 3:
        return None
    try:
        pg = Polygon(points)
        if not pg.is_valid:
            pg = pg.buffer(0)
        if pg.is_empty or pg.geom_type != "Polygon":
            return None
        return pg
    except Exception:
        return None


def _safe_wall_polygon(wall: dict[str, Any]) -> Polygon | None:
    try:
        pg = _wall_outline(wall)
        if not pg.is_valid:
            pg = pg.buffer(0)
        if pg.is_empty:
            return None
        return pg
    except Exception:
        return None


class EvidenceGraph:
    """
    In-memory evidence graph holding 6 structured dictionaries:
    `views`, `observations`, `clauses`, `instances`, `relations`, and `lineage_edges`.
    """

    def __init__(self, project: str = "") -> None:
        self.project: str = str(project or "")
        self.views: dict[str, dict[str, Any]] = {}
        self.observations: dict[str, dict[str, Any]] = {}
        self.clauses: dict[str, dict[str, Any]] = {}
        self.instances: dict[str, dict[str, Any]] = {}
        self.relations: dict[str, dict[str, Any]] = {}
        self.lineage_edges: dict[str, dict[str, Any]] = {}
        self._counters: dict[str, int] = {
            "VIEW": 0,
            "OBS": 0,
            "CLS": 0,
            "INST": 0,
            "REL": 0,
            "LIN": 0,
        }

    def _next_id(self, prefix: str, store: dict[str, Any]) -> str:
        while True:
            self._counters[prefix] = self._counters.get(prefix, 0) + 1
            cand = f"{prefix}-{self._counters[prefix]:04d}"
            if cand not in store:
                return cand

    def _resolve_id(self, raw: Any, prefix: str, store: dict[str, Any]) -> str:
        if raw is not None:
            s = str(raw).strip()
            if s:
                return s
        return self._next_id(prefix, store)

    def record_view(self, view: dict[str, Any]) -> str:
        if not isinstance(view, dict):
            raise TypeError("view must be a dict")
        vid = self._resolve_id(view.get("view_id"), "VIEW", self.views)
        rec = _sanitize_json(view)
        rec["view_id"] = vid
        self.views[vid] = rec
        return vid

    def record_observation(self, obs: dict[str, Any]) -> str:
        if not isinstance(obs, dict):
            raise TypeError("obs must be a dict")
        oid = self._resolve_id(obs.get("obs_id"), "OBS", self.observations)
        sanitized = _sanitize_json(obs)
        rec: dict[str, Any] = {
            "obs_id": oid,
            "view_id": sanitized.get("view_id"),
            "handle": sanitized.get("handle"),
            "insert_path": sanitized.get("insert_path") if isinstance(sanitized.get("insert_path"), list) else [],
            "raw_text": sanitized.get("raw_text"),
            "value": sanitized.get("value"),
            "unit": sanitized.get("unit"),
            "dim_endpoints": sanitized.get("dim_endpoints"),
            "crop_bbox_mm": sanitized.get("crop_bbox_mm"),
            "dedup_group_id": sanitized.get("dedup_group_id"),
        }
        for k, v in sanitized.items():
            if k not in rec:
                rec[k] = v
        self.observations[oid] = rec
        return oid

    def record_clause(self, clause: dict[str, Any]) -> str:
        if not isinstance(clause, dict):
            raise TypeError("clause must be a dict")
        cid = self._resolve_id(clause.get("clause_id"), "CLS", self.clauses)
        sanitized = _sanitize_json(clause)
        rec: dict[str, Any] = {
            "clause_id": cid,
            "clause_kind": sanitized.get("clause_kind"),
            "subject": sanitized.get("subject"),
            "attribute": sanitized.get("attribute"),
            "operator": sanitized.get("operator"),
            "condition": sanitized.get("condition"),
            "exception": sanitized.get("exception"),
            "scope": sanitized.get("scope"),
            "quote": sanitized.get("quote"),
            "source": sanitized.get("source"),
        }
        for k, v in sanitized.items():
            if k not in rec:
                rec[k] = v
        self.clauses[cid] = rec
        return cid

    def record_instance(self, inst: dict[str, Any]) -> str:
        if not isinstance(inst, dict):
            raise TypeError("inst must be a dict")
        eid = self._resolve_id(inst.get("element_id"), "INST", self.instances)
        sanitized = _sanitize_json(inst)
        rec: dict[str, Any] = {
            "element_id": eid,
            "project": str(sanitized.get("project") if sanitized.get("project") is not None else self.project),
            "storey_id": sanitized.get("storey_id"),
            "axis_span": sanitized.get("axis_span"),
            "code": sanitized.get("code"),
            "host_id": sanitized.get("host_id"),
            "bbox_xyz_mm": sanitized.get("bbox_xyz_mm"),
            "category": sanitized.get("category"),
            "field_states": (
                sanitized.get("field_states") if isinstance(sanitized.get("field_states"), dict) else {}
            ),
        }
        for k, v in sanitized.items():
            if k not in rec:
                rec[k] = v
        self.instances[eid] = rec
        return eid

    def record_relation(self, rel: dict[str, Any]) -> str:
        if not isinstance(rel, dict):
            raise TypeError("rel must be a dict")
        rid = self._resolve_id(rel.get("relation_id"), "REL", self.relations)
        sanitized = _sanitize_json(rel)
        rec: dict[str, Any] = {
            "relation_id": rid,
            "src_id": sanitized.get("src_id"),
            "dst_id": sanitized.get("dst_id"),
            "kind": sanitized.get("kind"),
            "scope": sanitized.get("scope"),
            "support_ids": sanitized.get("support_ids") if isinstance(sanitized.get("support_ids"), list) else [],
            "counter_ids": sanitized.get("counter_ids") if isinstance(sanitized.get("counter_ids"), list) else [],
            "status": sanitized.get("status"),
        }
        for k, v in sanitized.items():
            if k not in rec:
                rec[k] = v
        self.relations[rid] = rec
        return rid

    def record_lineage(
        self,
        old_id: str,
        new_ids: list[str],
        *,
        reason: str,
        handles: list[str] | tuple[str, ...] = (),
    ) -> None:
        src = str(old_id or "").strip()
        if not src:
            raise ValueError("old_id must be non-empty")
        clean_new = list(dict.fromkeys(str(n).strip() for n in (new_ids or []) if str(n).strip()))
        clean_handles = list(dict.fromkeys(str(h).strip() for h in (handles or ()) if str(h).strip()))
        edge_id = self._next_id("LIN", self.lineage_edges)
        self.lineage_edges[edge_id] = {
            "edge_id": edge_id,
            "old_id": src,
            "new_ids": clean_new,
            "reason": str(reason or ""),
            "handles": clean_handles,
        }

    def resolve_lineage(self, entity_id: str) -> list[str]:
        """Cycle-safe BFS returning sorted unique terminal leaf descendants (or non-empty descendants)."""
        start = str(entity_id or "").strip()
        if not start:
            return []

        adj: dict[str, list[str]] = {}
        for edge in self.lineage_edges.values():
            src = str(edge.get("old_id") or "").strip()
            if not src:
                continue
            targets = adj.setdefault(src, [])
            for dst in edge.get("new_ids") or []:
                ds = str(dst).strip()
                if ds and ds not in targets:
                    targets.append(ds)

        if not adj.get(start):
            return [start]

        visited: set[str] = {start}
        descendants: set[str] = set()
        leaves: set[str] = set()
        queue: deque[str] = deque([start])

        while queue:
            cur = queue.popleft()
            children = adj.get(cur) or []
            if not children:
                if cur != start:
                    leaves.add(cur)
                continue
            for nxt in children:
                if nxt != start:
                    descendants.add(nxt)
                if nxt in visited:
                    continue
                visited.add(nxt)
                queue.append(nxt)

        if leaves:
            return sorted(leaves)
        if descendants:
            return sorted(descendants)
        return [start]

    def query_objects_in_bbox(
        self,
        project: str,
        bbox_xyz_mm: tuple[float, float, float, float, float, float],
        categories: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Fixed safe read-only spatial AABB query (no arbitrary SQL exposed)."""
        if not isinstance(bbox_xyz_mm, (list, tuple)) or len(bbox_xyz_mm) != 6:
            raise ValueError("bbox_xyz_mm must be a 6-tuple (x0, y0, z0, x1, y1, z1)")
        if not all(_is_finite_number(v) for v in bbox_xyz_mm):
            raise ValueError("bbox_xyz_mm coordinates must be finite numbers")
        qx0, qy0, qz0, qx1, qy1, qz1 = (float(v) for v in bbox_xyz_mm)
        if qx0 > qx1 or qy0 > qy1 or qz0 > qz1:
            raise ValueError("bbox_xyz_mm min bounds must not exceed max bounds")

        proj_key = str(project or "")
        cat_filter = (
            {str(c).strip().lower() for c in categories if str(c).strip()}
            if categories is not None
            else None
        )

        hits: list[dict[str, Any]] = []
        for eid in sorted(self.instances.keys()):
            inst = self.instances[eid]
            if str(inst.get("project") if inst.get("project") is not None else self.project) != proj_key:
                continue
            if cat_filter is not None:
                inst_cat = str(inst.get("category") or "").strip().lower()
                if inst_cat not in cat_filter:
                    continue
            norm = _normalize_bbox_xyz(inst.get("bbox_xyz_mm"))
            if norm is None:
                continue
            ex0, ey0, ez0, ex1, ey1, ez1 = norm
            if ex1 < qx0 or ex0 > qx1 or ey1 < qy0 or ey0 > qy1 or ez1 < qz0 or ez0 > qz1:
                continue
            hits.append(deepcopy(inst))
        return hits

    def audit_hosts_readonly(
        self,
        elements: list[dict[str, Any]],
        *,
        confirm: Any = None,
    ) -> dict[str, Any]:
        """
        Read-only host-binding audit reusing `cad2bim.geo.host_relink.restore_hosts`
        in strict non-preview mode (`preview=False`). Caller `elements` are never mutated.
        """
        by_id: dict[str, dict[str, Any]] = {}
        wall_poly_cache: dict[str, Polygon | None] = {}
        for el in elements or []:
            if not isinstance(el, dict):
                continue
            eid = str(el.get("element_id") or "")
            if eid:
                by_id[eid] = el

        # `restore_hosts` constructs an internal WallIndex and operates strictly on a deepcopy.
        try:
            _, relink_log = _restore_hosts(elements, confirm=confirm, preview=False)
        except (ValueError, KeyError, TypeError) as exc:
            pre_checked = sum(
                1
                for el in (elements or [])
                if isinstance(el, dict)
                and el.get("category") in ("window", "door")
                and el.get("ifc_class") != "IfcCurtainWall"
            )
            return {
                "checked": pre_checked,
                "separated_gt_50mm": 0,
                "separated_gt_1m": 0,
                "different_level": 0,
                "xy_separated_different_level": 0,
                "absent_or_non_wall": 0,
                "relinkable_count": 0,
                "pending_dxf_confirm_count": 0,
                "clash_held_count": 0,
                "verified_count": 0,
                "held_count": 0,
                "preserve_touching_count": 0,
                "traces_sample": [],
                "error": _scrub_str(f"{type(exc).__name__}:{exc}"),
            }
        trace_by_id: dict[str, dict[str, Any]] = {}
        for tr in relink_log:
            if isinstance(tr, dict) and tr.get("element_id"):
                trace_by_id[str(tr["element_id"])] = tr

        checked = 0
        separated_gt_50mm = 0
        separated_gt_1m = 0
        different_level = 0
        xy_separated_different_level = 0
        absent_or_non_wall = 0
        relinkable_count = 0
        verified_count = 0
        held_count = 0
        preserve_touching_count = 0
        pending_dxf_confirm_count = 0
        clash_held_count = 0
        compact_traces: list[dict[str, Any]] = []

        for el in elements or []:
            if not isinstance(el, dict):
                continue
            if el.get("category") not in ("window", "door") or el.get("ifc_class") == "IfcCurtainWall":
                continue

            checked += 1
            eid = str(el.get("element_id") or "")
            old_id = el.get("host_id")
            old = by_id.get(str(old_id)) if old_id is not None else None
            tr = trace_by_id.get(eid)

            is_absent_or_non_wall = (
                old is None or old.get("category") != "wall" or not old.get("profile_mm")
            )
            is_different_level = False
            if is_absent_or_non_wall:
                absent_or_non_wall += 1
            elif old.get("storey_id") != el.get("storey_id"):
                different_level += 1
                is_different_level = True

            dist_mm: float | None = None
            if tr is not None and _is_finite_number(tr.get("distance_mm")):
                dist_mm = float(tr["distance_mm"])
            elif not is_absent_or_non_wall and old is not None:
                old_key = str(old.get("element_id") or "")
                if old_key not in wall_poly_cache:
                    wall_poly_cache[old_key] = _safe_wall_polygon(old)
                wpoly = wall_poly_cache[old_key]
                opoly = _safe_polygon(el.get("void_profile_mm") or el.get("profile_mm"))
                if wpoly is not None and opoly is not None:
                    try:
                        d_val = float(opoly.distance(wpoly))
                        if math.isfinite(d_val):
                            dist_mm = d_val
                    except Exception:
                        pass

            if dist_mm is not None:
                if is_different_level:
                    if dist_mm > 50.0:
                        xy_separated_different_level += 1
                else:
                    if dist_mm > 50.0:
                        separated_gt_50mm += 1
                    if dist_mm > 1000.0:
                        separated_gt_1m += 1

            status = str(tr.get("status") or "held") if tr is not None else "held"
            clash_ids = list(tr.get("clash_ids") or []) if tr is not None else []
            raw_dxf = tr.get("raw_dxf") if tr is not None else None
            anchor = tr.get("anchor") if tr is not None else None

            if status == "relink":
                relinkable_count += 1
            elif status == "verified":
                verified_count += 1
            elif status == "preserve_touching":
                preserve_touching_count += 1
            else:
                status = "held"
                held_count += 1
                if clash_ids:
                    clash_held_count += 1
                elif anchor is not None and raw_dxf == "unchecked":
                    pending_dxf_confirm_count += 1

            reason = None
            if tr is not None and tr.get("reason") is not None:
                reason = str(tr.get("reason"))
            elif tr is None:
                reason = "missing_void_profile_mm"

            compact_traces.append({
                "element_id": eid,
                "storey_id": el.get("storey_id"),
                "previous_host": old_id,
                "distance_mm": round(dist_mm, 2) if dist_mm is not None else None,
                "status": status,
                "anchor": anchor,
                "anchor_role": tr.get("anchor_role") if tr is not None else None,
                "raw_dxf": raw_dxf,
                "clash_ids": clash_ids,
                "reason": reason,
            })

        compact_traces.sort(
            key=lambda t: (
                _SAMPLE_STATUS_PRIORITY.get(str(t.get("status")), 9),
                0 if t.get("anchor") is not None and t.get("raw_dxf") == "unchecked" and not t.get("clash_ids") else 1,
                0 if (t.get("distance_mm") or 0.0) > 50.0 else 1,
                -(t.get("distance_mm") or -1.0),
                str(t.get("element_id") or ""),
            )
        )

        return {
            "checked": checked,
            "separated_gt_50mm": separated_gt_50mm,
            "separated_gt_1m": separated_gt_1m,
            "different_level": different_level,
            "xy_separated_different_level": xy_separated_different_level,
            "absent_or_non_wall": absent_or_non_wall,
            "relinkable_count": relinkable_count,
            "pending_dxf_confirm_count": pending_dxf_confirm_count,
            "clash_held_count": clash_held_count,
            "verified_count": verified_count,
            "held_count": held_count,
            "preserve_touching_count": preserve_touching_count,
            "traces_sample": compact_traces[:_SAMPLE_TRACE_LIMIT],
        }

    def to_dict(self) -> dict[str, Any]:
        """Return a clean JSON-serializable snapshot of the graph."""
        return _sanitize_json({
            "schema_version": "1.0",
            "project": self.project,
            "summary": {
                "view_count": len(self.views),
                "observation_count": len(self.observations),
                "clause_count": len(self.clauses),
                "instance_count": len(self.instances),
                "relation_count": len(self.relations),
                "lineage_edge_count": len(self.lineage_edges),
            },
            "views": deepcopy(self.views),
            "observations": deepcopy(self.observations),
            "clauses": deepcopy(self.clauses),
            "instances": deepcopy(self.instances),
            "relations": deepcopy(self.relations),
            "lineage_edges": deepcopy(self.lineage_edges),
        })


_GEOMETRY_DIGEST_KEYS: tuple[str, ...] = (
    "element_id",
    "category",
    "geometry_type",
    "profile_mm",
    "holes_mm",
    "vertices_mm",
    "faces",
    "z_bottom_mm",
    "z_top_mm",
)


def _geometry_digest(elements: list[dict[str, Any]]) -> str:
    """Deterministic SHA-256 digest over element geometry fields only."""
    payload = [
        [el.get(k) for k in _GEOMETRY_DIGEST_KEYS] if isinstance(el, dict) else None
        for el in (elements or ())
    ]
    return sha256(json.dumps(payload, allow_nan=False).encode("utf-8")).hexdigest()


def _extract_dxf_entity_segments(entity: Any) -> list[list[list[float]]]:
    """Extract 2D line segments from a raw LINE or non-arc LWPOLYLINE entity."""
    if entity is None:
        return []
    try:
        etype = entity.dxftype()
    except Exception:
        return []
    if etype == "LINE":
        try:
            s = entity.dxf.start
            e = entity.dxf.end
            x0, y0 = float(s[0]), float(s[1])
            x1, y1 = float(e[0]), float(e[1])
        except Exception:
            return []
        if not (math.isfinite(x0) and math.isfinite(y0) and math.isfinite(x1) and math.isfinite(y1)):
            return []
        return [[[x0, y0], [x1, y1]]]
    if etype == "LWPOLYLINE":
        try:
            if getattr(entity, "has_arc", False):
                return []
            pts = list(entity.vertices_in_wcs())
            if getattr(entity, "closed", False) and pts:
                pts.append(pts[0])
        except Exception:
            return []
        segs: list[list[list[float]]] = []
        for a, b in zip(pts, pts[1:]):
            try:
                x0, y0 = float(a[0]), float(a[1])
                x1, y1 = float(b[0]), float(b[1])
            except Exception:
                continue
            if math.isfinite(x0) and math.isfinite(y0) and math.isfinite(x1) and math.isfinite(y1):
                segs.append([[x0, y0], [x1, y1]])
        return segs
    return []


def _check_lines_independent(
    opening: dict[str, Any],
    trace: dict[str, Any],
    world_segments: dict[str, list[list[list[float]]]],
    *,
    width_override: float | None = None,
) -> str:
    """Independent axis-aligned wall-face endpoint check against opening local axes."""
    angle_raw = opening.get("angle_rad")
    center_raw = opening.get("center_mm")
    width_raw = width_override if width_override is not None else opening.get("width_mm")
    thick_raw = opening.get("host_thickness_mm")
    if (
        not _is_finite_number(angle_raw)
        or not _is_finite_number(width_raw)
        or not _is_finite_number(thick_raw)
        or not isinstance(center_raw, (list, tuple))
        or len(center_raw) < 2
        or not (_is_finite_number(center_raw[0]) and _is_finite_number(center_raw[1]))
    ):
        return "missing_opening_fields"
    angle = float(angle_raw)
    width = float(width_raw)
    thick = float(thick_raw)
    if width <= 0.0 or thick <= 0.0:
        return "missing_opening_fields"
    center = np.array([float(center_raw[0]), float(center_raw[1])], dtype=float)
    u = np.array([math.cos(angle), math.sin(angle)], dtype=float)
    v = np.array([-u[1], u[0]], dtype=float)
    seen: set[int] = set()
    for h in trace.get("source_handles") or ():
        for seg in world_segments.get(h, ()):
            pts = np.asarray(seg, dtype=float)
            if pts.shape != (2, 2) or not np.isfinite(pts).all():
                continue
            ds = pts - center
            xs = ds @ u
            ys = ds @ v
            if (
                abs(float(ys[0] - ys[1])) > 1.0
                or float(min(xs[0], xs[1])) > width * 0.5 + 1.0
                or float(max(xs[0], xs[1])) < -width * 0.5 - 1.0
                or abs(float(xs[0] - xs[1])) < 1.0
            ):
                continue
            y_mean = 0.5 * float(ys[0] + ys[1])
            if abs(abs(y_mean) - thick * 0.5) <= 1.0:
                seen.add(1 if y_mean > 0.0 else 0)
    if len(seen) == 2:
        return "both_faces"
    return "one_face" if seen else "not_confirmed"


def build_raw_dxf_face_confirmer(
    doc_arch: Any,
    frames_by_view: dict[str, Any] | None,
    elements: list[dict[str, Any]],
) -> Callable[[dict[str, Any], dict[str, Any]], str]:
    """
    Build a deterministic raw-DXF dual-check face confirmer for `host_relink.restore_hosts`.

    Scans `doc_arch.modelspace()` once (O(N)) and caches raw LINE and non-arc LWPOLYLINE
    segments ONLY for handles referenced by `wall`, `door`, or `window` elements.
    """
    needed_handles: set[str] = set()
    for el in elements or ():
        if not isinstance(el, dict):
            continue
        if el.get("category") not in ("wall", "door", "window"):
            continue
        prov = el.get("provenance")
        if not isinstance(prov, dict):
            continue
        for h in prov.get("handles") or ():
            if isinstance(h, str) and h:
                needed_handles.add(h)
        h_single = prov.get("handle")
        if isinstance(h_single, str) and h_single:
            needed_handles.add(h_single)

    seg_cache: dict[str, list[list[list[float]]]] = {}
    if doc_arch is not None and needed_handles:
        try:
            msp = doc_arch.modelspace()
            for ent in msp.query("LINE LWPOLYLINE"):
                try:
                    h = ent.dxf.get("handle", None)
                except Exception:
                    continue
                if not isinstance(h, str) or h not in needed_handles:
                    continue
                segs = _extract_dxf_entity_segments(ent)
                if segs:
                    seg_cache[h] = segs
        except Exception:
            seg_cache = {}

    frames = frames_by_view if isinstance(frames_by_view, dict) else {}

    def confirm(opening: dict[str, Any], trace: dict[str, Any]) -> str:
        prov = opening.get("provenance") if isinstance(opening.get("provenance"), dict) else {}
        if prov.get("file") != "architecture.dxf":
            return "unhandled_file"
        if prov.get("insert_path"):
            return "missing_transform"
        frame = frames.get(prov.get("view_id"))
        if not isinstance(frame, dict) or frame.get("transform_2d") is None:
            return "missing_transform"
        try:
            m = np.asarray(frame["transform_2d"], dtype=float)
        except (TypeError, ValueError):
            return "invalid_transform"
        if m.shape != (3, 3) or not np.isfinite(m).all():
            return "invalid_transform"
        if not np.allclose(m[:2, :2].T @ m[:2, :2], np.eye(2), atol=1e-6, rtol=0.0):
            return "invalid_transform"
        if not np.allclose(m[2, :], np.array([0.0, 0.0, 1.0]), atol=1e-6, rtol=0.0):
            return "invalid_transform"

        src_handles = [str(h) for h in (trace.get("source_handles") or ()) if isinstance(h, str) and h]
        op_handles = [str(h) for h in (prov.get("handles") or ()) if isinstance(h, str) and h]
        world: dict[str, list[list[list[float]]]] = {}
        for h in dict.fromkeys(src_handles + op_handles):
            segs = seg_cache.get(h)
            if not segs:
                world[h] = []
                continue
            transformed: list[list[list[float]]] = []
            for seg in segs:
                pts = np.array(
                    [[seg[0][0], seg[0][1], 1.0], [seg[1][0], seg[1][1], 1.0]],
                    dtype=float,
                ) @ m.T
                transformed.append([
                    [float(pts[0, 0]), float(pts[0, 1])],
                    [float(pts[1, 0]), float(pts[1, 1])],
                ])
            world[h] = transformed

        verdict = _check_faces(opening, trace, world)
        independent = _check_lines_independent(opening, trace, world)
        if independent == verdict == "not_confirmed":
            width = _double_leaf_span(opening, trace, world)
            if (
                width is not None
                and _check_lines_independent(opening, trace, world, width_override=float(width)) == "both_faces"
            ):
                return "double_leaf_faces"
        return verdict if verdict == independent else "disagreement"

    return confirm


def apply_verified_host_relinks(
    elements: list[dict[str, Any]],
    *,
    doc_arch: Any = None,
    frames_by_view: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Apply strict raw-DXF dual-confirmed host relinking via read-only `host_relink.restore_hosts`
    while strictly guaranteeing zero geometry mutation (fail-closed on geometry digest mismatch).
    """
    orig_list = list(elements or [])
    try:
        before_hash = _geometry_digest(orig_list)
    except (TypeError, ValueError) as exc:
        return orig_list, {
            "applied": False,
            "relinked_count": 0,
            "strict_roles": {},
            "strict_types": {},
            "strict_reasons": {},
            "raw_dxf_counts": {},
            "geometry_unchanged": True,
            "relink_error": _scrub_str(f"digest:{type(exc).__name__}:{exc}"),
        }

    if doc_arch is None or not frames_by_view:
        return orig_list, {
            "applied": False,
            "relinked_count": 0,
            "strict_roles": {},
            "strict_types": {},
            "strict_reasons": {},
            "raw_dxf_counts": {},
            "geometry_unchanged": True,
            "geometry_hash": before_hash,
        }

    confirmer = build_raw_dxf_face_confirmer(doc_arch, frames_by_view, orig_list)
    try:
        updated, admissions = _restore_hosts(orig_list, confirm=confirmer, preview=False)
    except (ValueError, KeyError, TypeError) as exc:
        return orig_list, {
            "applied": False,
            "relinked_count": 0,
            "strict_roles": {},
            "strict_types": {},
            "strict_reasons": {},
            "raw_dxf_counts": {},
            "geometry_unchanged": True,
            "geometry_hash": before_hash,
            "relink_error": _scrub_str(f"{type(exc).__name__}:{exc}"),
        }

    try:
        after_hash = _geometry_digest(updated)
    except (TypeError, ValueError) as exc:
        return orig_list, {
            "applied": False,
            "relinked_count": 0,
            "strict_roles": {},
            "strict_types": {},
            "strict_reasons": {},
            "raw_dxf_counts": {},
            "geometry_unchanged": False,
            "geometry_hash": before_hash,
            "relink_error": _scrub_str(f"after_digest:{type(exc).__name__}:{exc}"),
        }

    if after_hash != before_hash:
        return orig_list, {
            "applied": False,
            "relinked_count": 0,
            "strict_roles": {},
            "strict_types": {},
            "strict_reasons": {},
            "raw_dxf_counts": {},
            "geometry_unchanged": False,
            "geometry_hash": before_hash,
            "after_geometry_hash": after_hash,
        }

    by_id = {
        str(el.get("element_id") or ""): el
        for el in updated
        if isinstance(el, dict) and el.get("element_id")
    }
    accepted = [tr for tr in admissions if isinstance(tr, dict) and tr.get("status") == "relink"]
    strict_roles = dict(sorted(Counter(str(tr.get("anchor_role") or "unknown") for tr in accepted).items()))
    strict_types = dict(
        sorted(
            Counter(
                str((by_id.get(str(tr.get("element_id") or "")) or {}).get("category") or "unknown")
                for tr in accepted
            ).items()
        )
    )
    strict_reasons = dict(
        sorted(
            Counter(
                str(tr.get("reason"))
                for tr in admissions
                if isinstance(tr, dict) and tr.get("reason")
            ).items()
        )
    )
    raw_dxf_counts = dict(
        sorted(
            Counter(
                str(tr.get("raw_dxf"))
                for tr in admissions
                if isinstance(tr, dict) and tr.get("raw_dxf") is not None
            ).items()
        )
    )

    return updated, {
        "applied": True,
        "relinked_count": len(accepted),
        "strict_roles": strict_roles,
        "strict_types": strict_types,
        "strict_reasons": strict_reasons,
        "raw_dxf_counts": raw_dxf_counts,
        "geometry_unchanged": True,
        "geometry_hash": before_hash,
    }
