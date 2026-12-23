import ezdxf
from cad2bim.views.plan_splitter import detect_floor_plan_views
from cad2bim.io.spec_parser import parse_instruction
from cad2bim.geo.elevation_extractor import extract_storey_elevations
from pathlib import Path
ok=0
for c in ('001','002','003','004','005','006','007','008','009','010'):
    d=Path(f'data/preliminary/{c}')
    doc=ezdxf.readfile(str(d/'input/architecture.dxf'))
    views=detect_floor_plan_views(doc,'arch')
    spec=parse_instruction(d/'instruction.md')
    try:
        ev=extract_storey_elevations(doc,views,spec)
        print(c,'OK',[(e['storey_id'],round(e['elevation_mm'])) for e in ev]); ok+=1
    except Exception as e: print(c,'ERR',str(e)[:100])
print('OK count',ok)
