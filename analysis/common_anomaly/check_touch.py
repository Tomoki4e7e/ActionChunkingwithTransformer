"""sanity check: expected contact size from the joints minus the measured one (J+ of ../mixed_state), with and without the removal of the finger-on-finger pattern, on the events used here -> out/check_touch.txt"""
from pathlib import Path; exec(open(Path(__file__).with_name('score.py')).read().split('# ---- features')[0]); from tactile_empty_pattern import EmptyPattern
CK=R/'log/sock_v4/off_nogeom_noattn/20261222_0027_24'; EP=EmptyPattern(CK/'tactile_empty_pattern.npz'); q=np.load(CK/'dataset_stats.npz'); sd=q['qpos_std']; T_={'L':slice(126,216),'R':slice(36,126)}; out=[]
V=pd.read_csv(OWN/'out/events.csv'); Hd=pd.read_csv(OWN/'out/holds.csv').set_index('run'); at=pd.read_csv(R/'analysis/real_1224/regrasp/attempts.csv'); at=at[at.n==1].set_index(['run','side']).close
E=pd.read_csv(OWN/'out/events_raw.csv'); sl=E[(E.kind=='slip')&(E['sub']=='mid')]; N=Hd[(Hd.outcome=='dressed')&(Hd.L=='grasp')&(Hd.R=='grasp')&~Hd.index.isin(sl.run)&(Hd.held<=200)].index
def auc(p,n): p,n=np.array(p),np.array(n); return (p[:,None]>n).mean()+.5*(p[:,None]==n).mean()
for nm,ep in (('pattern removed (made from empty closes)',1),('raw touch',0)):
    def size(S): x=(EP.apply(S.astype(float)) if ep else S.astype(float))/sd; x=x-x[:20].mean(0); return np.stack([np.sqrt((x[:,T_[h]]**2).mean(1)) for h in 'LR'],1).astype(np.float32)
    J=np.concatenate([S[:,:18] for _,S in tr]); m,s=J.mean(0),J.std(0)+1e-6; X=torch.as_tensor((J-m)/s,device=DEV); Y=torch.as_tensor(np.concatenate([size(S) for _,S in tr]),device=DEV); nets=[]
    for k in range(3):
        torch.manual_seed(k); n=torch.nn.Sequential(torch.nn.Linear(18,128),torch.nn.ReLU(),torch.nn.Linear(128,2)).to(DEV); o=torch.optim.AdamW(n.parameters(),1e-3)
        for i in range(2500): j=torch.randint(len(X),(1024,),device=DEV); l=((n(X[j]+.1*torch.randn_like(X[j]))-Y[j])**2).mean(); o.zero_grad(); l.backward(); o.step()
        nets.append(n)
    def sig(S):
        with torch.no_grad(): return torch.stack([n(torch.as_tensor((S[:,:18]-m)/s,device=DEV).float()) for n in nets]).mean(0).cpu().numpy()-size(S)
    G={r:sig(np.load(OWN/f'cache/state_{r}.npy')) for r in set(V.run)|set(N)}; w=lambda r,h,a,b:np.median(G[r][a:b,'LR'.index(h)])
    for h in 'RL':
        p=[w(e.run,h,e.t+3,min(e.t+13,e.end)) for e in V[V.kind=='miss '+h].itertuples()]; z=[w(r,h,int(at[r,h])+3,int(at[r,h])+13) for r in N]; out.append(f'{nm}: miss {h} v normal AUC {auc(p,z):.2f}')
    sd_={(e.run,e.onset):e.side for e in E[E.kind=='slip'].rename(columns={'t':'onset'}).itertuples()}
    p=[w(e.run,sd_[e.run,e.t],e.t+3,e.t+23) for e in V[V.kind.str.startswith('slip')].itertuples()]; z=[w(r,h,int(Hd.s[r])+30,int(Hd.s[r]+Hd.held[r])) for r in N for h in 'LR']; out.append(f'{nm}: slip (slipped hand) v normal pull AUC {auc(p,z):.2f}')
    p=[max(w(e.run,h,e.t+60,e.t+140) for h in 'LR') for e in V[V.kind=='heel'].itertuples()]; z=[max(w(r,h,int(Hd.s[r])+30,int(Hd.s[r]+Hd.held[r])) for h in 'LR') for r in N]; out.append(f'{nm}: heel v normal pull AUC {auc(p,z):.2f}')
print('\n'.join(out)); (OWN/'out/check_touch.txt').write_text('\n'.join(out)+'\n')
