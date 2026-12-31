import sys; sys.dont_write_bytecode=True
from pathlib import Path
OV=Path(__file__).resolve().parent; R0=OV.parents[1]
_s=(OV.parent/'first_grasp_error/swap.py').read_text().split("S={'左腕")[0].replace("Path(__file__).resolve().parent",f"Path('{OV.parent/'first_grasp_error'}')"); exec(_s)
sys.path.insert(0,str(R/'analysis/regrasp_attention')); import torch
from opening import opening; from regrasp_reach_eval import demo_episodes
E1=pd.read_csv(ME.parent/'regrasp_error_causes/out/cycles.csv'); LT=slice(126,216)
net=PL.model
while not hasattr(net,'transformer'): net=net.model
GR={}; net.backbones[0].register_forward_hook(lambda _,i,o: GR.__setitem__('b',o[0][0].detach().float().cpu().numpy())); net.transformer.encoder.register_forward_hook(lambda _,i,o: GR.__setitem__('e',(o[0] if isinstance(o,tuple) else o).detach().float().cpu().numpy()))
def run_(S,I,bs=128):
    P=[];B=[];H=[]
    for a in range(0,len(S),bs):
        n=len(S[a:a+bs]); c=PL([np.asarray(s,np.float32) for s in S[a:a+bs]],I[a:a+bs])
        for q in c: j=np.flatnonzero(q[:,16]<.025); P.append(pos(q[j[0] if len(j) else 49,RA][None])[0][0])
        e=GR['e']; e=e if e.shape[0]==n else e.transpose(1,0,2); B.append(GR['b'].reshape(n,-1).astype(np.float16)); H.append(e[:,-80:].reshape(n,-1).astype(np.float16))
    return np.array(P),np.concatenate(B),np.concatenate(H)
def scenes(leads,nre=4):
    """(kind, run, close, lead, step)"""
    o=[('1回目',r,int(F.close[r]),l,int(F.close[r])-l) for r in F.index for l in leads]
    for r,g in E1[(E1.n>1)&E1.prevmiss&E1.run.isin(F.index)].groupby('run'):
        for x in g.iloc[np.unique(np.linspace(0,len(g)-1,min(len(g),nre)).astype(int))].itertuples(): o+=[('空振り後',r,int(x.close),l,int(x.close)-l) for l in leads if x.topen>l]
    return [s for s in o if st(s[1])[0][s[4],16]>.035]
OP={}
def op(r,t):
    if (r,t) not in OP: OP[r,t]=opening(cv2.cvtColor(im(r,t),cv2.COLOR_RGB2BGR))
    return OP[r,t]
