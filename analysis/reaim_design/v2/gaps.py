"""Control gaps > 1 s of all robot runs: step, clock time (from the run's end = csv mtime), length (read-only)"""
import glob,os,datetime as D,pandas as pd,numpy as np
N={}; rows=[]
for f in glob.glob('output/online/*/inference.csv'):
    try: v=pd.read_csv(f,usecols=['step','image_monotonic_s'])
    except Exception: continue
    t=v.image_monotonic_s.to_numpy(float); x=np.diff(t)
    if len(x)<20: continue
    e=os.path.getmtime(f); d=D.datetime.fromtimestamp(e); N.setdefault(d.date(),[0,0.]); N[d.date()][0]+=1; N[d.date()][1]+=t[-1]-t[0]
    for i in np.flatnonzero(x>1): rows.append((e,d.date(),f.split('/')[2],i+1,len(x)+1,x[i],D.datetime.fromtimestamp(e-(t[-1]-t[i])).strftime('%H:%M:%S')))
for r in sorted(rows): print(*r[1:3],f'step {r[3]}/{r[4]} gap {r[5]:.2f} s at {r[6]}')
for k in sorted(N): print(k,'runs',N[k][0],'minutes',round(N[k][1]/60,1),'gaps',sum(r[1]==k for r in rows))
