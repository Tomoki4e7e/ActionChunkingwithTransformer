"""CPU, one process. Plans of ④, ⑬ and ④ with held touch (L / R) -> out/plans/<src>__<name>.npz (t, S, p4, p13, hL, hR; p: 30 steps x 18)"""
from common import *
import time, torch; torch.set_num_threads(4)
from regrasp_reach_eval import Planner, demo_episodes, real_episodes
import modality_split_act as MS
CK={'m4':ROOT/'log/sock_v4/off_nogeom_noattn/20261222_0027_24/policy_epoch_16000_seed_0.ckpt','m13':ROOT/'log/sock_v4/off_nogeom_noattn_handsplit/20261223_0721_38/policy_epoch_16000_seed_0.ckpt'}
P=OUT/'plans'; P.mkdir(exist_ok=True)
S=np.load(DATA/'train/robot_states.npy',mmap_mode='r'); n=np.diff(np.load(DATA/'train/episode_end.npy'),prepend=0); held={}
for s in 'LR':
    v=[]
    for i in range(len(n)):
        x=np.asarray(S[i,:n[i]],np.float64); c=x[:,TAC[s]]-x[:5,TAC[s]].mean(0); m=(x[:,W[s]]<.025)&(np.linalg.norm(c,axis=1)>=1500)
        if m.any(): v.append(c[m].mean(0))
    held[s]=np.mean(v,0); print('template',s,len(v),round(np.linalg.norm(held[s])),flush=True)
np.savez(OUT/'held_touch.npz',**held)
pl={m:Planner(CK[m],'cpu') for m in CK}; net=pl['m13'].model
while not hasattr(net,'transformer'): net=net.model
if not hasattr(net,'_modality_split'): MS.install(net)
def run(m,X,I): return np.concatenate([pl[m](list(X[a:a+8]),I[a:a+8])[:,:30,:18] for a in range(0,len(X),8)]).astype(np.float32)
def go(e,ts):
    f=P/f"{e['src']}__{e['name']}.npz"
    if f.is_file() or not len(ts): return
    t0=time.time(); X=e['S'][ts]; I=[e['img'](int(t)) for t in ts]; o=dict(t=ts,S=e['S'],p4=run('m4',X,I),p13=run('m13',X,I))
    for s in 'LR':
        Y=X.copy(); Y[:,TAC[s]]=e['S'][:5,TAC[s]].mean(0)+held[s]; o['h'+s]=run('m4',Y,I)
    np.savez(f,**o); print(e['src'],e['name'],len(ts),round(time.time()-t0,1),flush=True)
for r,g in closes().groupby('run'):
    e=next(real_episodes(str(ONLINE/f'eval_{r}'),1)); go(e,np.arange(g.close.min(),min(len(e['S'])-1,g.close.max()+151),2))
for sp in ('test','eval'):
    for e in demo_episodes(DATA,sp): go(e,np.arange(0,len(e['S'])-15,2))
