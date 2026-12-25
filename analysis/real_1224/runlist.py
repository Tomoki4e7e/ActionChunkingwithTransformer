"""All robot runs of 2026-12-24 (read-only on the logs): settings, steps, duration, image gaps, controller resets, load at that time -> out/runlist.csv"""
import json,glob,datetime as D,numpy as np,pandas as pd
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent/'out'; rows=[]; ref=None; J=D.timedelta(hours=9)
for f in sorted(glob.glob(str(ROOT/'output/online/*/run.json')),key=lambda f:json.load(open(f)).get('started','')):
    p=Path(f).parent; m=json.load(open(f)); s=D.datetime.fromisoformat(m['started'])+J
    if s.date()!=D.date(2026,12,24): continue
    c={k:v for k,v in m.items() if k not in('started','output')}; ref=ref or c; diff={k:(ref.get(k),v) for k,v in c.items() if ref.get(k)!=v}
    r=dict(run=p.name,start=s.strftime('%H:%M:%S'),ckpt='/'.join(m['ckpt_path'].split('/')[-3:]),diff=str(diff) if diff else '')
    try:
        t=pd.read_csv(p/'inference.csv',usecols=['step','image_monotonic_s']).image_monotonic_s.to_numpy(); R=pd.read_csv(p/'raw_state.csv',usecols=['step','image_monotonic_s'])
        x=np.diff(t); u=R.image_monotonic_s.to_numpy(); q=R.step.to_numpy(); w=np.diff(u); fill=int((q<0).sum()); i0=int(np.flatnonzero(q>=0)[0]); end=D.datetime.fromtimestamp((p/'inference.csv').stat().st_mtime)
        r.update(end=end.strftime('%H:%M:%S'),steps=len(t),dur=t[-1]-t[0],med=np.median(x),p95=np.percentile(x,95),max=x.max(),stops=' '.join(f'{int(i)+1}:{x[i]:.2f}s@{(end-D.timedelta(seconds=t[-1]-t[i])).strftime("%H:%M:%S")}' for i in np.flatnonzero(x>.3)),n15=int((x>.15).sum()),resets=int(((q[1:]<0)&(q[:-1]>=0)).sum()),imgmax=w[i0:].max())
    except Exception as e: r['stops']=f'unreadable: {type(e).__name__} {e}'
    rows.append(r)
d=pd.DataFrame(rows); d.to_csv(OUT/'runlist.csv',index=False,float_format='%.4g'); pd.set_option('display.width',300,'display.max_colwidth',90,'display.max_rows',99); print(d.round(3).to_string())
