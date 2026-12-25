"""Control interval of the robot runs since a time (read-only).  control_dt.py '2026-12-24 12:00'"""
import sys,glob,os,datetime as D,pandas as pd,numpy as np
t0=D.datetime.fromisoformat(sys.argv[1]).timestamp()
for f in sorted((f for f in glob.glob('output/online/*/inference.csv') if os.path.getmtime(f)>t0),key=os.path.getmtime):
    d=pd.read_csv(f,usecols=lambda k:k=='image_monotonic_s'); c=list(d.columns)
    if not c: continue
    v=d[c[0]].to_numpy(float)
    x=np.diff(v); x=x[np.isfinite(x)]
    if len(x)<20: continue
    print(D.datetime.fromtimestamp(os.path.getmtime(f)).strftime('%H:%M:%S'),f.split('/')[2],c[0],f'n {len(x)} median {np.median(x):.4f} p95 {np.percentile(x,95):.4f} max {x.max():.3f} s, over .15 s: {(x>.15).sum()}')
