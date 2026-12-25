"""What happens after an empty close: opened? delay, arm travel until the opening, next close (delay, displacement, touch) -> out/reopen.csv"""
from common import *
C=pd.read_csv(OUT/'closes.csv');rows=[];E=C[C.label.isin(['empty'])&~((C.run=='m13bin_normal_5cm_02')&(C.side=='R'))]
for r in E.itertuples():
    S=np.rad2deg(pd.read_csv(ONLINE/f'eval_{r.run}'/'inference.csv',usecols=[f'observed_{i}' for i in range(18)]).to_numpy());a=slice(0,7) if r.side=='L' else slice(9,16)
    o=r.open if r.open>0 else r.T-1;ot=C[(C.run==r.run)&(C.side!=r.side)];x=ot[(ot.close<=o)&((ot.open>o-30)|(ot.open<0))&((ot.open<o+30)&(ot.open>0))]
    nx=C[(C.run==r.run)&(C.side==r.side)&(C.n==r.n+1)]
    rows.append(dict(run=r.run,model=r.model,cfg=r.cfg,pos=r.pos,side=r.side,n=r.n,close=r.close,opened=r.open>0,delay=r.held if r.open>0 else np.nan,left_after=r.T-r.close,travel=np.sqrt(((S[o,a]-S[r.close,a])**2).mean()),
      other_opens_within3s=len(x)>0,wait=nx.close.iloc[0]-r.open if len(nx) else np.nan,moved=nx.moved.iloc[0] if len(nx) else np.nan,next=nx.label.iloc[0] if len(nx) else ''))
d=pd.DataFrame(rows);d.to_csv(OUT/'reopen.csv',index=False,float_format='%.2f');pd.set_option('display.width',250,'display.max_rows',200)
f=d[d.n==1];print(f.round(1).to_string())
for nm,q in(('first',f),('all',d)):
    print(nm);print(q.groupby(['cfg','model','side']).agg(n=('n','size'),opened=('opened','sum'),within2s=('delay',lambda v:(v<=20).sum()),d50=('delay','median'),dmin=('delay','min'),dmax=('delay','max'),travel=('travel','median'),both=('other_opens_within3s','sum'),wait=('wait','median'),moved=('moved','median'),next_grasp=('next',lambda v:(v=='grasp').sum()),nexts=('next',lambda v:(v!='').sum())).round(1).to_string())
F=C[(C.n==1)&(C.label=='grasp')&(C.open>0)];print('firm hold length',F.groupby(['cfg','model','side']).held.describe()[['count','min','50%','max']])
for n in('m4_nogeom_noattn_goalret','m13_hand_split_goalret'):
    q=pd.read_csv(ROOT/f'analysis/progress_act/out/{n}_rollout.csv');q=q[q.config=='plain'];print(n,q[q.open>=0].groupby(['mode','side']).open.describe()[['count','min','50%','75%','max']])
