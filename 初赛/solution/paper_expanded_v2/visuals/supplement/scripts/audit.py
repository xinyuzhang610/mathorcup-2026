"""Read-only checks for the exported scientific figures."""
from pathlib import Path
from PIL import Image
import hashlib, json

V=Path(__file__).resolve().parents[1]
supplement=V.name=='supplement'
O=V/'figures'
if not O.exists():
    package=next(p for p in V.parents if p.name=='AMCB2603302附件')
    O=package/'论文图片'
records=[]
for n in range(1,11 if supplement else 20):
    name=('supplement' if supplement else 'figure')+f'{n:02}'
    paths=[next(O.rglob(name+'.'+e)) for e in ['png','svg','pdf']]
    for p in paths:assert p.is_file(),p
    with Image.open(paths[0]) as im:
        assert abs(im.info['dpi'][0]-360)<.1
        size=im.size
    assert '<svg' in paths[1].read_text('utf8')
    records.append({'figure':name,'pixels':size,'sha256':{p.suffix:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}})
print(json.dumps({'status':'passed','figures':records},ensure_ascii=False,indent=2))
