import sys; from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'arm_hold_on_miss'))
from common import *
ME=Path(__file__).resolve().parent/'out'
def events(cap=2):
    c=pd.read_csv(REAL/'closes.csv'); c=c[~((c.run.str.startswith('m13bin_normal_5cm_02'))&(c.side=='R'))]; ev=[]
    for (r,s),g in c.sort_values('n').groupby(['run','side'],sort=False):
        g=g.reset_index(drop=True); k=0
        for a,b in zip(g.itertuples(),g.iloc[1:].itertuples()):
            if a.label=='empty' and a.open>0:
                k+=1
                if k>cap: break
                ev.append(dict(run=r,model=a.model,pos=a.pos,side=s,n=a.n,close=a.close,open=a.open,close2=b.close,label2=b.label,first=a.n==1))
    return pd.DataFrame(ev)
def frames(ev):
    rows=[]
    for i,e in ev.iterrows():
        rows+=[dict(e,ev=i,phase='A',t=e.close-5),dict(e,ev=i,phase='C',t=min(e.open+10,e.close2-1)),dict(e,ev=i,phase='D',t=e.close2-5)]
    c=pd.read_csv(REAL/'runs.csv'); c=c[(c.L1=='firm')&(c.R1=='firm')]
    for r in c.itertuples():
        for s,t in (('L',r.Lc),('R',r.Rc)): rows.append(dict(run=r.run,model=r.model,pos=r.pos,side=s,phase='G',t=int(t)-5,ev=-1))
    return pd.DataFrame(rows)
if __name__=='__main__':
    ev=events(); print(ev.to_string()); f=frames(ev); u=f[['run','t']].drop_duplicates().sort_values(['run','t']).reset_index(drop=True); print(len(f),len(u),(f.phase=='G').sum())
    u.to_csv(ME/'label_frames.csv',index_label='id')
