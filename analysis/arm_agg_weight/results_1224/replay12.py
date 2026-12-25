"""Plans of the 12 runs recomputed from the recorded inputs, passed through the program code: (a) does the logged command match the setting in run.json, (b) where do the averaged command and the network's newest plan point after the first right miss, for both weightings. -> replay12.txt, trace.csv"""
import sys; from pathlib import Path
ME=Path(__file__).resolve().parent; sys.path[:0]=[str(ME.parent)]
from sim import *; import json; ME=Path(__file__).resolve().parent
PL=Planner(CK,'cuda:0'); f=pd.read_csv(ME/'first.csv').set_index('run'); cl=pd.read_csv(ME/'closes.csv'); o=[]; tr=[]
for p in sorted((R/'output/online').glob('eval_m4r2bin_*avg_*')):
    r=p.name[13:]; d=pd.read_csv(p/'inference.csv',usecols=c+['step']+[f'predicted_{i}' for i in range(18)]); S=d[c].to_numpy(); pr=d[[f'predicted_{i}' for i in range(18)]].to_numpy(); k0=json.loads((p/'run.json').read_text()); kk=k0.get('arm_agg_weight',k0.get('args',{}).get('arm_agg_weight') if isinstance(k0.get('args'),dict) else None); C=[]
    for a in range(0,len(S),64):
        im=[cv2.cvtColor(cv2.imread(str(p/'inputs'/f'{int(s):06d}.png')),cv2.COLOR_BGR2RGB) for s in d.step[a:a+64]]; C.append(PL(list(S[a:a+64].astype(np.float32)),im)[...,:18].astype(float))
    C=np.concatenate(C); U={}
    for k in(None,.05):
        P=Pol(k,[],0); u=[]
        for t in range(len(S)): P.now=C[t]; u.append(P._ensemble_step(None,S[t],t)[1])
        U[k]=np.array(u)
    e={k:np.rad2deg(np.abs(U[k][:,A]-pr[:,A])) for k in U}
    o.append(f'{r} run.json K={kk} | logged minus rebuilt, deg median/p99/max: old {np.median(e[None]):.4f}/{np.percentile(e[None],99):.3f}/{e[None].max():.3f}, K=.05 {np.median(e[.05]):.4f}/{np.percentile(e[.05],99):.3f}/{e[.05].max():.3f}')
    if f.loc[r,'first']=='empty':
        g=cl[(cl.run==r)&(cl.side=='R')].sort_values('n'); m=pos(S[:,RA])[:,0]; a=int(g.close.iloc[0]); xo=m[a]; po,pn=pos(U[None][:,RA])[:,0]-xo,pos(U[.05][:,RA])[:,0]-xo; X=pos(C[...,RA])[...,0]-xo; y=pos(S[:,RA])[:,1:]
        for t in range(max(0,a-20),min(len(S),a+150)):
            w=C[t,:,16]; j=np.flatnonzero(w<.025); tr.append(dict(run=r,t=t,rel=t-a,hand=m[t]-xo,cmd_old=po[t],cmd_new=pn[t],newest0=X[t,0],newest10=X[t,10],newest25=X[t,25],plan_close=X[t,j[0]] if len(j) else np.nan,width=S[t,16],y=y[t,0]-y[a,0],z=y[t,1]-y[a,1]))
    print(o[-1],flush=True)
D=pd.DataFrame(tr); D.to_csv(ME/'trace.csv',index=False,float_format='%.4g')
for r,g in D.groupby('run'): o.append('\n'+r+'\n'+g[g.rel.isin([-20,-10,0,5,10,12,15,17,20,22,25,30,33,36,40,45,50,60,70,80,91,100,120,133,149])].round(3).to_string(index=False))
(ME/'replay12.txt').write_text('\n'.join(o)); print('\n'.join(o[12:]))
