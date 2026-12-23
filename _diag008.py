"""008：抓真实轴号标签写法，并对照轴号标签白名单正则。"""

import sys
from collections import Counter

import ezdxf

sys.path.insert(0, "src")
from cad2bim.geo import grid_aligner as ga  # noqa: E402
from cad2bim.views.dxf_utils import iter_grid_entities  # noqa: E402

print("VALID_AXIS_LABEL_RE =", getattr(ga, "VALID_AXIS_LABEL_RE", None) and ga.VALID_AXIS_LABEL_RE.pattern)

doc = ezdxf.readfile("data/preliminary/008/input/architecture.dxf")
labels = Counter()
for ent in iter_grid_entities(doc):
    if ent.dxftype() == "INSERT" and ent.attribs:
        for a in ent.attribs:
            t = (a.dxf.text or "").strip()
            if t and len(t) <= 8:
                labels[t] += 1
print("\ntop attrib labels:", labels.most_common(24))

if hasattr(ga, "VALID_AXIS_LABEL_RE"):
    rx = ga.VALID_AXIS_LABEL_RE
    print("\nmatched?", {k: bool(rx.match(k)) for k, _ in labels.most_common(18)})
