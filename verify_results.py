"""Read-only validation of archived final records."""
import csv, math, statistics
from pathlib import Path
from collections import defaultdict
root=Path(__file__).resolve().parent/'results'
def read(name):
    with (root/name).open(encoding='utf-8',newline='') as f: return list(csv.DictReader(f))
raw=read('final_sonuclari.csv')
summary=read('final_ozet.csv')
energy=read('final_enerji.csv')
groups=defaultdict(list)
for a in raw: groups[a['model'],a['veri_orani']].append(a)
assert len(raw)==45 and len(summary)==9 and len(groups)==9 and len(energy)==90
for a in summary:
    g=groups[a['model'],a['veri_orani']]
    assert len(g)==5 and {int(x['seed']) for x in g}==set(range(42,47))
    for k,v in a.items():
        for suffix,fn in [('_ortalama',statistics.mean),('_standart_sapma',statistics.stdev)]:
            if k.endswith(suffix):
                x=fn(float(z[k[:-len(suffix)]]) for z in g)
                assert math.isclose(float(v),x,rel_tol=1e-9,abs_tol=1e-12),k
e={a['project_name']:a for a in energy}
assert len(e)==90
for a in raw:
    for phase,field in [('Egitim','egitim_enerji_kwh'),('Tahmin','tahmin_enerji_kwh')]:
        key=f"{a['model']}_veri_{a['veri_orani']}_tekrar_{a['tekrar']}_{phase}"
        assert math.isclose(float(a[field]),float(e[key]['energy_consumed']),rel_tol=1e-9),key
print('PASS: 45 runs; 9 groups with 5 seeds; 90 energy records; all summary values match.')
