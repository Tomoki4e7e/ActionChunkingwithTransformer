"""後から: 腕に渡す触覚だけ「当たる場所」を学習中に揺らすと、覚え込みが減るか（小さなネット）-> out/aug.txt
揺らし方は tac_aug の場所と同じ: 点ごとの対数正規倍率 sd=1、全体の強さは保つ。フレームではなく試行×8通りの倍率（1回の入力の中で一定）。評価時は揺らさない。強さは揺らす前の値。"""
from pathlib import Path
import sys; TR=Path(__file__).resolve().parent; sys.path.insert(0,str(TR)); sys.argv=['x','N']
exec((TR/'info.py').read_text().split("G={(s,d)")[0])
import torch.nn as nn; torch.manual_seed(0); HM=T[T.dom=='学習用教示'].groupby('pos').hand.mean()
def fw(d):
    X=[];y=[];g=[]
    for r,x in T[T.dom==d].iterrows(): S0=state(r); t=np.arange(x.t0+5,x.close+1,3); X.append(fr(S0,'L',t)[0]); y+= [x.hand-HM[x.pos]]*len(t); g+=[len(X)]*len(t)
    return np.concatenate(X),np.array(y),np.array(g)
D1,D2=fw('学習用教示'),fw('未使用教示'); u=np.sqrt((D1[0]**2).mean()); V=torch.tensor(VT['L'][:16].copy(),dtype=torch.float32,device='cuda'); tt=lambda a:torch.tensor(np.asarray(a),dtype=torch.float32,device='cuda')
def feat(c,k):   # c: 標準化後
    n=c.norm(dim=1,keepdim=True)/9.5
    return n if k==0 else (torch.cat([c@V[:k].T/3,n],1) if k<90 else torch.cat([c,n],1))
def ev(y,p,g): a=pd.DataFrame({'y':y,'p':p,'g':g}).groupby('g').mean(); i=np.random.default_rng(0).integers(0,len(a),(2000,len(a))); y,p=a.y.to_numpy(),a.p.to_numpy(); m=1-((y-p)[i]**2).sum(1)/(y[i]**2).sum(1); return f'{1-((y-p)**2).sum()/(y**2).sum():+.2f} [{np.percentile(m,2.5):+.2f},{np.percentile(m,97.5):+.2f}]'
X1,y1,X2=tt(D1[0]/u),tt(D1[1]/15),tt(D2[0]/u)
for k,l in ((0,'強さ1'),(2,'主成分2+強さ'),(4,'主成分4+強さ'),(8,'主成分8+強さ'),(90,'90個+強さ')):
    for sd in ((0,) if k==0 else (0,.5,1.)):
        pa=pb=0
        for s in range(3):
            torch.manual_seed(s); d=feat(X1[:2],k).shape[1]; N=nn.Sequential(nn.Linear(d,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,1)).cuda(); o=torch.optim.Adam(N.parameters(),1e-3,weight_decay=1e-5)
            for it in range(2500):
                b=torch.randint(len(X1),(256,),device='cuda'); c=X1[b]; n=feat(c,0)
                if sd: q=c.view(-1,30,3)*torch.exp(sd*torch.randn(256,30,1,device='cuda')); q=q.reshape(-1,90); c=q*c.norm(dim=1,keepdim=True)/q.norm(dim=1,keepdim=True).clamp_min(1e-6)
                L=((N(feat(c,k))[:,0]-y1[b])**2).mean(); o.zero_grad(); L.backward(); o.step()
            with torch.no_grad(): pa=pa+N(feat(X1,k))[:,0].cpu().numpy()*5; pb=pb+N(feat(X2,k))[:,0].cpu().numpy()*5
        say(f'{l} 揺らし{sd}: 学習 {ev(D1[1],pa,D1[2])} 未使用 {ev(D2[1],pb,D2[2])}')
(TR/'out/aug.txt').write_text('\n'.join(out)+'\n')
