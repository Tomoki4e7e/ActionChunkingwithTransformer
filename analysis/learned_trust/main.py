import sys; from train import *
t0=time.time(); kind=sys.argv[1]; R3='r3' in sys.argv; R2='r2' in sys.argv or R3; AUG[0]=R3
Nr=[seq(t,h) for t in D for h in 'LR']; Ps=[pseudo(f) for f in sorted((ME/('pseudo2' if R2 else 'pseudo')).glob('*.npz'))]; cd=c[c.grp=='demo_c']; emp=set(cd[cd.miss==1].tag); print('demos with an empty close kept out of training:',len(emp),'| pseudo',len(Ps),round(time.time()-t0),flush=True)
def demo_eval(get): 
    O={(s['tag'],s['h']):apply(get(s['tag']),s) for s in Nr}; OP={s['name']:apply(get(s['tag']),s) for s in Ps}; return O,score_pseudo(Ps,OP)
B0,p0=demo_eval(lambda t:'now'); rows=[]
import pickle
def real_sets():
    Q=c[c.tag.str.startswith('real')]; S={(t,h):seq(t,h) for t in Q.tag.unique() for h in 'LR'}; oc=pd.read_csv(R/'analysis/rl_data_audit/out/closes_all.csv'); oc=oc[oc.n==1].set_index(['run','side']); cf=pd.read_csv(PT/'out/confirm.csv'); q=[]
    for x in cf.itertuples():
        k=oc.loc[(x.run,x.h)]; a=max(0,int(k.close)-60); s=old(x.run,x.h,a); S[s['tag'],x.h]=s; q.append(dict(tag=s['tag'],h=x.h,n=1,close=k.close-a,end=min(k.close-a+k.held,len(s['C'])),opened=False,miss=x.miss,grp='old'))
    return pd.concat([Q,pd.DataFrame(q)]),S
RQ,RS=real_sets(); RB={k:apply('now',s) for k,s in RS.items()}; print('loaded',round(time.time()-t0),flush=True)
def real_eval(ms):
    O={k:apply(ms,s) for k,s in RS.items()}; r={}
    for g in ('trial','other','old'):
        q=RQ[RQ.grp==g]; x=score_miss(q,O)
        if g!='old': x|=score_closes(q,O,RB); x['arm']=np.percentile(np.concatenate([jump(v[1]) for k,v in O.items() if k[0] in set(q.tag)]),99)
        r|={f'{g}_{k}':v for k,v in x.items()}
    return r
def add(name,get,final):
    O,p=demo_eval(get); rows.append(dict(name=name,**p,**{'d_'+k:v for k,v in score_closes(cd,O,B0).items()},**real_eval(final))); print({k:(round(float(v),2) if not isinstance(v,str) else v) for k,v in rows[-1].items()},flush=True)
if kind=='S1': add('now',lambda t:'now','now'); add('rule',lambda t:'rule','rule')
if R3:
    for pj in (1.,3.):
        for lam in (1.,3.,10.):
            PJ[0]=pj; ms=[fit(kind,'O1e',lam,[s for s in Nr if fold[s['tag']]!=k and s['tag'] not in emp],[s for s in Ps if fold[s['tag']]!=k and s['tag'] not in emp]) for k in range(5)]
            torch.save([m.state_dict() for m in ms],ME/f'out/r3_{kind}_{lam:g}_{pj:g}.pt'); rb=[]
            for z_ in range(5): rg=np.random.default_rng(z_); rb.append(score_closes(cd,{(s['tag'],s['h']):apply([ms[fold[s['tag']]]],s,rg) for s in Nr},B0))
            add(f'{kind}_lam{lam:g}_pj{pj:g}',lambda t:[ms[fold[t]]],ms); rows[-1]|=dict(rob_ontime=np.mean([r['ontime'] for r in rb]),rob_wrong=np.mean([r['wrong'] for r in rb])); print(round(time.time()-t0),flush=True)
    pd.DataFrame(rows).to_csv(ME/f'out/r3_{kind}.csv',index=False,float_format='%.4f'); raise SystemExit
for obj in (('O1e','O3') if R2 else ('O1','O2')):
    for lam in (.3,1.,3.):
        ms=[fit(kind,obj,lam,[s for s in Nr if fold[s['tag']]!=k and s['tag'] not in emp],[s for s in Ps if fold[s['tag']]!=k and s['tag'] not in emp]) for k in range(5)]
        torch.save([m.state_dict() for m in ms],ME/f'out/{kind}_{obj}_{lam:g}.pt'); add(f'{kind}_{obj}_{lam:g}',lambda t:[ms[fold[t]]],ms); print(round(time.time()-t0),flush=True)
pd.DataFrame(rows).to_csv(ME/('out/r'+('2' if R2 else '')+f'_{kind}.csv'),index=False,float_format='%.4f')
