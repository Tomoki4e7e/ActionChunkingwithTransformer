"""A 情報, C 覚え込みやすさ -> out/info_A.txt, out/info_C.txt（引数 A か C）"""
from pathlib import Path
import sys; TR=Path(__file__).resolve().parent; sys.path.insert(0,str(TR))
exec((TR/'swap90.py').read_text().split("if __name__")[0]); from sklearn.linear_model import LogisticRegression; from sklearn.neural_network import MLPRegressor; from sklearn.metrics import roc_auc_score; import warnings; warnings.filterwarnings('ignore')
out=[]; say=lambda s:(print(s,flush=True),out.append(s)); rng=np.random.default_rng(0); FE['90個']=lambda c,s:c; TQ={'L':slice(18,27),'R':slice(27,36)}; PT_=np.load(R/'log/tactile_empty_pattern/both.npz'); PN={'L':PT_['left_u'],'R':PT_['right_u']}
def fr(S0,s,t): X=EPT.apply(S0.astype(np.float64)); b=X[:20].mean(0); return X[t][:,SD[s]]-b[SD[s]],S0[t][:,TQ[s]].astype(float)-S0[:20,TQ[s]].mean(0)
# 力覚→合力（線形、学習用教示の保持中）
def frames(rs,s):
    o=[]
    for r in rs:
        S0=state(r); w=S0[:,7 if s=='L' else 16]; a=(int(T.t0[r])+5) if s=='L' else int(T.close[r])+5; e=np.flatnonzero(w[a:]>.035); e=a+int(e[0])-5 if len(e) else len(S0)-1
        if e-a>10: t=np.arange(a,e,5); o.append((r,*fr(S0,s,t),fr(S0,s,np.maximum(t-5,0))[0]))
    return o
G={(s,d):frames(T.index[T.dom==d],s) for s in 'LR' for d in ('学習用教示','未使用教示','実機')}; LF={}
for s in 'LR': c=np.concatenate([g[1] for g in G[s,'学習用教示']]); q=np.concatenate([g[2] for g in G[s,'学習用教示']]); LF[s]=np.linalg.lstsq(q,f_res(c),rcond=None)[0]
def ft(n,c,q,p,s):
    if n=='合力+強さ+変化8': a=np.c_[f_res(c),f_str(c)]; return np.c_[a,a-np.c_[f_res(p),f_str(p)]]
    if n=='力覚の予測との残差7': e=q@LF[s]; return np.c_[f_res(c),f_res(c)-e,f_str(c)]
    return FE[n](c,s)
NM=['強さ1','合力3','合力+強さ4','合力+強さ+変化8','主成分2','主成分4','主成分8','主成分16','力覚の予測との残差7','90個']
if sys.argv[1]=='A':
    # (i)(ii)
    at=pd.read_csv(R/'analysis/real_1224/regrasp/attempts.csv',low_memory=False); at=at[at.src.isin(['1224','old'])]; Q=[]
    for x in at[at.label.isin(['empty','grasp'])&(at.held>=13)].sort_values('n').drop_duplicates(['run','side','label']).itertuples():
        S0=st(x.run)[0]; t=int(x.close)+10; e=int(x.open); raw=S0[:,SD[x.side]].astype(float)-S0[:20,SD[x.side]].mean(0); w=np.array([raw[k:k+5].mean(0) for k in range(int(x.close)+15,max(e-5,int(x.close)+15),3)]); sl=np.nan
        if x.label=='grasp' and len(w): n=np.linalg.norm(w,axis=1); sl=bool(((w@PN[x.side]/np.maximum(n,1)>.85)&(n>1500)).any())
        c,q=fr(S0,x.side,np.array([t])); p,_=fr(S0,x.side,np.array([t-5])); Q.append((x.run,x.side,x.label,sl,c[0],q[0],p[0]))
    def auc(X,y,g):
        X=(X-X.mean(0))/(X.std(0)+1e-9); f=pd.factorize(np.array(g))[0]%10; p=np.zeros(len(y))
        for k in range(10):
            m=f==k
            if m.any() and len(set(y[~m]))>1: p[m]=LogisticRegression(C=.1 if X.shape[1]<20 else .01,class_weight='balanced',max_iter=300).fit(X[~m],y[~m]).decision_function(X[m])
        return p
    def bs(y,p,b=None):
        a=np.flatnonzero(y);z=np.flatnonzero(~y); i=[np.r_[rng.choice(a,len(a)),rng.choice(z,len(z))] for _ in range(500)]; v=[roc_auc_score(y[k],p[k])-(roc_auc_score(y[k],b[k]) if b is not None else 0) for k in i]; return np.percentile(v,[2.5,97.5])
    for s in 'LR':
        for l,sel,yy in (('空振り対把持',lambda q:True,lambda q:q[2]=='empty'),('後で脱落対保持',lambda q:q[2]=='grasp' and q[3]==q[3],lambda q:bool(q[3]))):
            z=[q for q in Q if q[1]==s and sel(q)]; y=np.array([yy(q) for q in z]); g=[q[0] for q in z]; c,q,p=(np.array([v[k] for v in z]) for k in (4,5,6))
            if y.sum()<5: say(f'(A) {s} {l}: 例が{y.sum()}で評価しない'); continue
            base=None; o=[]
            for n in NM:
                v=auc(ft(n,c,q,p,s),y,g); 
                if base is None: base=v
                d=bs(y,v,base) if n!='強さ1' else (0,0); o.append(f'{n} {roc_auc_score(y,v):.2f}(差[{d[0]:+.2f},{d[1]:+.2f}])')
            say(f'(A) {s} {l} {y.sum()}/{(~y).sum()}: '+' '.join(o))
    # (iii) 腕トルク変化の説明率（位置合わせなし、学習用で当てはめ）
    for s in 'LR':
        o=[]; tr_=G[s,'学習用教示']; r2={}
        for n in NM[:8]+['90個']:
            X=[ft(n,a[1],a[2],a[3],s) for a in tr_]; m,sd=np.concatenate(X).mean(0),np.concatenate(X).std(0)+1e-9; A=np.c_[(np.concatenate(X)-m)/sd,np.ones(sum(map(len,X)))]; Y=np.concatenate([a[2] for a in tr_]); ys=Y.std(0); W=np.linalg.solve(A.T@A+len(A)*.01*np.eye(A.shape[1]),A.T@(Y/ys)); u=[]
            for d in ('未使用教示','実機'):
                ss=[]; my=np.concatenate([a[2] for a in G[s,d]]).mean(0)/ys
                for a in G[s,d]: B=np.c_[(ft(n,a[1],a[2],a[3],s)-m)/sd,np.ones(len(a[1]))]; h=a[2]/ys; ss.append((((h-B@W)**2).sum(),((h-my)**2).sum()))
                ss=np.array(ss); i=np.random.default_rng(0).integers(0,len(ss),(1000,len(ss))); v=1-ss[i,0].sum(1)/ss[i,1].sum(1); r2[n,d]=v; dd=np.percentile(v-r2['強さ1',d],[2.5,97.5]); u.append(f'{1-ss[:,0].sum()/ss[:,1].sum():+.2f}(差[{dd[0]:+.2f},{dd[1]:+.2f}])')
            o.append(f'{n} '+'/'.join(u))
        say(f'(A) {s} 腕トルクの説明率 未使用/実機: '+' | '.join(o))
else:
    # (iv)(C) 左の触覚 -> 右手の閉じ位置（位置内）
    def fw(d):
        X={n:[] for n in NM}; y=[];g=[]
        for r,x in T[T.dom==d].iterrows():
            S0=state(r); t=np.arange(x.t0+5,x.close+1,3); c,q=fr(S0,'L',t); p,_=fr(S0,'L',t-5)
            for n in NM: X[n].append(ft(n,c,q,p,'L'))
            y.append(np.full(len(t),x.hand-HM[x.pos])); g.append(np.full(len(t),len(g)))
        return {n:np.concatenate(v) for n,v in X.items()},np.concatenate(y),np.concatenate(g)
    HM=T[T.dom=='学習用教示'].groupby('pos').hand.mean(); X1,y1,g1=fw('学習用教示'); X2,y2,g2=fw('未使用教示'); o=[]; ep=lambda y,p,g:(lambda a:1-((a.y-a.p)**2).sum()/((a.y)**2).sum())(pd.DataFrame({'y':y,'p':p,'g':g}).groupby('g').mean())
    for n in NM:
        m,sd=X1[n].mean(0),X1[n].std(0)+1e-9; pa=np.zeros(len(y1)); pb=np.zeros(len(y2))
        for k in range(3): N=MLPRegressor(hidden_layer_sizes=(64,64),alpha=1e-3,max_iter=100,random_state=k).fit((X1[n]-m)/sd,y1/15); pa+=N.predict((X1[n]-m)/sd)*5; pb+=N.predict((X2[n]-m)/sd)*5
        o.append(f'{n} 学習{ep(y1,pa,g1):+.2f} 未使用{ep(y2,pb,g2):+.2f}')
    say('(C)(iv) 左の触覚→右手の閉じ位置の説明率: '+' | '.join(o))
(TR/f'out/info_{sys.argv[1]}.txt').write_text('\n'.join(out)+'\n')
if sys.argv[1]=='C':   # 主成分の寄与率と、実機の接触に対する当てはまり
    for s in 'LR':
        o=[]
        for d in ('学習用教示','未使用教示','実機'): c=np.concatenate([g[1] for g in G[s,d]]); o.append(d+' '+' '.join(f'k{k} {((c@VT[s][:k].T)**2).sum()/(c**2).sum():.2f}' for k in (1,2,4,8,16)))
        say(f'主成分で残る大きさ(二乗) {s}: '+' | '.join(o))
    (TR/'out/info_C.txt').write_text('\n'.join(out)+'\n')
