"""Same recorded frames through (4) and (13): fidelity to the log, planned left-hand position (px, linear joint->pixel fit) and close time. -> out/replay.csv"""
from common import *
from scipy.stats import wilcoxon,mannwhitneyu as mw
G=pd.read_csv(OUT/'gap.csv');R=pd.read_csv(OUT/'runs.csv').set_index('run');fit=np.load(ROOT/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb/scene_shift_fit.npz')
px=lambda q:q@fit['J_left'].T+fit['b_left'];rows=[]
def ens(c):   # controller rule: all covering chunks, weight exp(-.01 i), i = 0 oldest
    o=[]
    for t in range(len(c)):
        k=np.arange(max(0,t-49),t+1);w=np.exp(-.01*np.arange(len(k)));o.append((w[:,None]*c[k,t-k]).sum(0)/w.sum())
    return np.array(o)
for r in G.itertuples():
    D=load(ONLINE/f'eval_{r.run}');Lc=int(R.Lc[r.run]);S=D[[f'observed_{i}' for i in range(18)]].to_numpy();P=D[[f'predicted_{i}' for i in range(18)]].to_numpy();on=[t for t in range(Lc-15,Lc) if S[t,7]>.047][-1]
    row=dict(run=r.run,src=r.model,pos=r.pos,L1=r.L1,cmd_obs_x=px(P[on,:7])[0]-px(S[on,:7])[0],cmd_obs_deg=np.rad2deg(np.sqrt(((P[on,:7]-S[on,:7])**2).mean())))
    # when the hand came to rest: first step from which |x - x(on)| stays below 2 px
    x=px(S[:on+1,:7])[:,0];row['rest']=on-(np.flatnonzero(np.abs(x-x[-1])>2)[-1] if (np.abs(x-x[-1])>2).any() else 0)
    for m in('m4','m13'):
        c=np.load(OUT/'replay'/f'{r.run}_{m}.npy');e=ens(c);T=len(e)
        if m==r.model: row['fid']=np.rad2deg(np.abs(e[:Lc-2,:7]-P[:Lc-2,:7]).max())
        q=np.flatnonzero(e[:,7]<.030);row[f'{m}_close']=(q[0]-Lc) if len(q) else np.nan
        z=c[on-15:on+1];below=z[...,7]<.025;ok=below.any(1);kk=below.argmax(1);end=px(z[np.arange(len(z)),np.where(ok,kk,49),:7])[ok]
        row[f'{m}_plan']=np.median(end[:,0])-r.sock_x if ok.any() else np.nan;row[f'{m}_when']=np.median(kk[ok]) if ok.any() else np.nan;row[f'{m}_cmd']=px(e[on,:7])[0]-r.sock_x
        row[f'{m}_max']=px(c[on,:,:7])[:,0].max()-r.sock_x
    rows.append(row)
d=pd.DataFrame(rows);d.to_csv(OUT/'replay.csv',index=False,float_format='%.4g');pd.set_option('display.width',250,'display.max_columns',40);print(d.round(1).to_string())
d['g']=d.src+np.where(d.L1=='miss',' miss',' ok');n=['cmd_obs_x','cmd_obs_deg','rest','m4_plan','m13_plan','m4_cmd','m13_cmd','m4_close','m13_close','m4_when','m13_when'];print(d.groupby(['pos','g'])[n].mean().round(1).to_string())
for a in('plan','cmd','close'):
    for s,z in [('all',d),*d.groupby('src')]:
        q=(z[f'm13_{a}']-z[f'm4_{a}']).dropna();print(a,s,'m13-m4 median %.1f mean %.1f n=%d wilcoxon p=%.4f'%(q.median(),q.mean(),len(q),wilcoxon(q)[1]))
G['short']=G.L1!='firm'
for c in('gx','fgx','dx10','after'):print(c,'miss/shallow',G[G.short][c].median(),'firm',G[~G.short][c].median(),'p=%.3f'%mw(G[G.short][c],G[~G.short][c])[1],'| m13',G[G.model=='m13'][c].median(),'m4',G[G.model=='m4'][c].median(),'p=%.4f'%mw(G[G.model=='m13'][c],G[G.model=='m4'][c])[1])
from itertools import product
s=G.sort_values('gx');print(s[['run','L1','gx','fgx','dx10']].to_string())
print('rest p',mw(d[d.src=='m4'].rest,d[d.src=='m13'].rest)[1])
