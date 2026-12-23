"""用 CachedContext 批量取 bbox，修掉 detect_sheet_regions 在大图上的超时。

原实现对每个顶层 INSERT 单独调 bbox.extents([ent])，ezdxf 会对每个实例递归展开
整块内容；004/010 这种块大实体多的图纸会退化到分钟级。CachedContext 按块名缓存
块定义尺寸，实例只套变换，是 ezdxf 官方推荐做法。
"""

from pathlib import Path

p = Path("src/cad2bim/views/plan_splitter.py")
t = p.read_text(encoding="utf-8")

old = """            elif et == "INSERT":
                from ezdxf import bbox as _ezbbox

                ext = _ezbbox.extents([ent], fast=True)
                if not ext.has_data:
                    continue
                mn, mx = ext.min, ext.max
                box = (float(mn[0]), float(mn[1]), float(mx[0]), float(mx[1]))
                kind = "block"
                length = 0.0"""

new = """            elif et == "INSERT":
                # 用缓存上下文取块尺寸：逐个 extents 会递归展开整块，大图分钟级
                cache = _SHEET_BBOX_CTX.get(id(doc))
                if cache is None:
                    from ezdxf import bbox as _ezbbox

                    cache = _ezbbox.CachedContext(doc)
                    _SHEET_BBOX_CTX[id(doc)] = cache
                ext = cache.extents([ent])
                if not ext.has_data:
                    continue
                mn, mx = ext.min, ext.max
                box = (float(mn[0]), float(mn[1]), float(mx[0]), float(mx[1]))
                kind = "block"
                length = 0.0"""

assert old in t, "INSERT bbox anchor missing"
t = t.replace(old, new, 1)

# 缓存表（进程内，按 doc id 键）
t = t.replace(
    "_SHEET_GAP_MIN_MM = 8000.0",
    "_SHEET_BBOX_CTX: dict = {}\n_SHEET_GAP_MIN_MM = 8000.0",
    1,
)

p.write_text(t, encoding="utf-8")
compile(t, str(p), "exec")
print("cached bbox applied")
