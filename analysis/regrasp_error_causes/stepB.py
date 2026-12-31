"""B: 教示に「右手を開いたまま、閉じる位置へ下向きに戻る」動きがあるか。実機の1回目/閉じ直しと比べる -> out/stepB.txt"""
import sys; sys.dont_write_bytecode=True
from pathlib import Path
ME=Path(__file__).resolve().parent; R=ME.parents[1]; sys.path[:0]=[str(R/'src'),str(R/'analysis/real_1224/ensemble_cause')]
from common import pos,RA; import numpy as np,pandas as pd
from regrasp_reach_eval import demo_episodes
rng=np.random.default_rng(0); out=[]
def say(*a): s=' '.join(map(str,a)); print(s); out.append(s)
att=pd.read_csv(R/'analysis/real_1224/regrasp/attempts.csv'); dm=att[(att.side=='R')&att.src.str.startswith('demo')]
E=pd.read_csv(ME/'out/errors.csv'); L=(5,10,15,20,30); rows=[]
def seg(H,w,c,o0,src,run,n,lab,left,pos_):
    for l in L:
        t=c-l
        if t<max(o0,0) or w[t]<.03: continue
        d=H[c]-H[t]; rows.append(dict(src=src,run=run,n=n,label=lab,lead=l,dx=d[0],dy=d[1],dz=d[2],Lclosed=left[t]<.025,pos=pos_))
def paths(S,q,src,run,pos_):
    H=pos(S[:,RA]); w=S[:,16]; p=0
    for i,(c,o,l) in enumerate(q): seg(H,w,c,p,src,run,i+1,l,S[:,7],pos_); p=o
for sp in ('train','test','eval'):
    for e in demo_episodes(R/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb',sp):
        g=dm[(dm.run==e['name'])&(dm.src=='demo_'+sp)].sort_values('n'); paths(np.asarray(e['S'],float),[(int(a),int(b),l) for a,b,l in zip(g.close,g.open,g.label)],'demo_'+sp,e['name'],e['pos'])
for r,g in E.groupby('run'):
    S=pd.read_csv(R/'output/online'/r/'inference.csv',usecols=[f'observed_{i}' for i in range(18)]).to_numpy(); g=g.sort_values('n'); paths(S,[(int(a),int(b),l) for a,b,l in zip(g.close,g.open,g.label)],'real',r,g.pos.iloc[0])
D=pd.DataFrame(rows); D.to_csv(ME/'out/stepB.csv',index=False,float_format='%.4g')
D['g']=[('実機' if x=='real' else '学習教示' if x=='demo_train' else '未学習教示')+(' 1回目' if n==1 else ' 閉じ直し') for x,n in zip(D.src,D.n)]
say('閉じる l ステップ前から閉じるまでの手の移動（mm, 中央値, + = 脚の上へ）。下向き = dx < -5 mm の割合')
for (g,l),d in D.groupby(['g','lead']): say(f'{g} {l:2d}前 n{len(d):3d} 試行{d.run.nunique():3d}: 上下 {d.dx.median():+6.1f} [10-90% {d.dx.quantile(.1):+.0f},{d.dx.quantile(.9):+.0f}] 左右 {d.dy.median():+.1f} 前後 {d.dz.median():+.1f} | 下向き {(d.dx<-5).mean():.2f} ({int((d.dx<-5).sum())})')
(ME/'out/stepB.txt').write_text('\n'.join(out)+'\n')
