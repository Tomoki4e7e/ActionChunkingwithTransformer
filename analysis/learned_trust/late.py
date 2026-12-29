"""how late, and which signal fires before the close, for the learned S2 (round 3)"""
from train import *
def nets_(n): return [(lambda m:(m.load_state_dict(x),m.to(DEV).eval())[1])(Trust('S2',np.zeros(5,np.float32),np.ones(5,np.float32))) for x in torch.load(ME/f'out/{n}.pt',map_location=DEV)]
def msg(ms_):
    return ms_
q=c[c.tag.str.startswith('real')&(c.n==1)]; S={(x.tag,x.h):seq(x.tag,x.h) for x in q.itertuples()}; B0={k:apply('now',s) for k,s in S.items()}
sel=pd.read_csv(ME/'out/r3_S2.csv').set_index('name'); print(sel[['p_opens','rob_ontime','rob_wrong','p_arm']].round(3).to_string()); print('rule p_opens',pd.read_csv(ME/'out/r3_S1.csv').set_index('name').p_opens['rule'])
for n in ('r3_S2_1_3','r3_S2_3_3','r3_S2_10_3'):
    ck=torch.load(ME/f'out/{n}.pt',map_location=DEV); ms=[]
    for x in ck: m=Trust('S2',np.zeros(5,np.float32),np.ones(5,np.float32)).to(DEV); m.load_state_dict(x); ms.append(m)
    # mu, sg are not in the state dict: recompute per fold as in fit()
    if 'Nr' not in globals():
        Nr=[seq(t,h) for t in D for h in 'LR']; emp=set(c[(c.grp=='demo_c')&(c.miss==1)].tag); MU=[(lambda X:(X.mean(0),X.std(0)))(np.concatenate([s['F'] for s in Nr if fold[s['tag']]!=k and s['tag'] not in emp])) for k in range(5)]
    for m,(a,b) in zip(ms,MU): m.mu,m.sg=tt(a),tt(b)
    d={}
    for x in q.itertuples():
        O=apply(ms,S[x.tag,x.h]); s=max(x.close-30,0); a,b=[np.flatnonzero(o[0][s:x.close+10]<.025) for o in (O,B0[x.tag,x.h])]
        if len(b): d.setdefault((x.h,x.miss),[]).append((a[0] if len(a) else 99)-b[0])
    for k,v in sorted(d.items()): v=np.array(v); print(n,k,'n',len(v),'late>3:',(v>3).sum(),'>5:',(v>5).sum(),'>10 or none:',(v>10).sum(),'max shown',np.sort(v)[-8:])
