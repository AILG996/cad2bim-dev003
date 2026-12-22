"""同类几何双向 50 毫米邻近诊断。面积分层取样，目标使用连续三角面或线段。"""

import numpy as np
from numba import njit

TOL = 0.05


@njit(cache=True)
def close_to_surface(points, tris, mins, maxs, tol):
    result = np.zeros(len(points), dtype=np.bool_)
    for i in range(len(points)):
        x, y, z = points[i]
        for j in range(len(tris)):
            if (
                x < mins[j, 0]
                or x > maxs[j, 0]
                or y < mins[j, 1]
                or y > maxs[j, 1]
                or z < mins[j, 2]
                or z > maxs[j, 2]
            ):
                continue
            tri = tris[j]
            a, b, c = tri
            ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
            vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
            nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
            norm = nx * nx + ny * ny + nz * nz
            if (
                norm > 1e-24
                and ((x - a[0]) * nx + (y - a[1]) * ny + (z - a[2]) * nz) ** 2
                > tol * tol * norm
            ):
                continue
            inside = norm > 1e-24
            near_edge = False
            for e in range(3):
                p, q = tri[e], tri[(e + 1) % 3]
                dx, dy, dz = q[0] - p[0], q[1] - p[1], q[2] - p[2]
                sx, sy, sz = x - p[0], y - p[1], z - p[2]
                if (dy * sz - dz * sy) * nx + (dz * sx - dx * sz) * ny + (
                    dx * sy - dy * sx
                ) * nz < 0:
                    inside = False
                length2 = dx * dx + dy * dy + dz * dz
                t = (
                    max(0.0, min(1.0, (dx * sx + dy * sy + dz * sz) / length2))
                    if length2
                    else 0.0
                )
                if (sx - dx * t) ** 2 + (sy - dy * t) ** 2 + (
                    sz - dz * t
                ) ** 2 <= tol * tol:
                    near_edge = True
                    break
            if inside or near_edge:
                result[i] = True
                break
    return result


def triangles(row):
    v = row["v"]
    if len(row["f"]):
        return v[row["f"]]
    return np.stack((v[:-1], v[1:], v[1:]), axis=1)


def sample(row, rng):
    t = triangles(row)
    u, v = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    if not len(row["f"]):
        length = np.linalg.norm(u, axis=1)
        n = np.maximum(1, np.ceil(length * 100).astype(int))
        alpha = np.concatenate([(np.arange(m) + 0.5) / m for m in n])
        return np.repeat(t[:, 0], n, axis=0) + alpha[:, None] * np.repeat(
            u, n, axis=0
        ), np.repeat(length / n, n)
    area = np.linalg.norm(np.cross(u, v), axis=1) * 0.5
    n = np.maximum(1, np.ceil(area * 150).astype(int))
    a, b = rng.random((2, n.sum(), 1))
    a = np.sqrt(a)
    xyz = np.repeat(t[:, 0], n, axis=0) + a * (
        (1 - b) * np.repeat(u, n, axis=0) + b * np.repeat(v, n, axis=0)
    )
    return xyz, np.repeat(area / n, n)


def direction(source, target, rng):
    if not source:
        return None, 0
    hits = count = 0
    weight = 0.0
    if target:
        tris = np.concatenate([triangles(r) for r in target])
        mins, maxs = tris.min(axis=1) - TOL, tris.max(axis=1) + TOL
    for r in source:
        pts, w = sample(r, rng)
        matched = 0.0
        if target:
            mask = np.all((mins <= pts.max(axis=0)) & (maxs >= pts.min(axis=0)), axis=1)
            result = close_to_surface(pts, tris[mask], mins[mask], maxs[mask], TOL)
            matched = float(w[result].sum())
        total = float(w.sum())
        if total <= 0:
            raise ValueError("零面积或长度 " + r["id"])
        r["ratio"] = round(matched / total, 6)
        r["samples"] = len(pts)
        hits += matched
        count += len(pts)
        weight += total
    return round(hits / weight, 6), count
