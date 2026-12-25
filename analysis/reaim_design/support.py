"""C: near-contact training support and what plan() of scene_shift.py really shifts -> out/support.txt"""
from common import *
from scene_shift import SceneShift,SceneShiftConfig
from diagnose import closes
SS=SceneShift(SceneShiftConfig(p=1.0),DATA); rows=[]; L=[]
def pr(x): print(x); L.append(str(x))
for e in episodes('train'):
    S=e['S'].astype(float)
    for s in 'LR':
        c=closes(S,s); prev=0; seen_empty=False
        for n,(k,end,lab) in enumerate(c):
            for t in range(prev,k):
                if S[t,W[s]]<.035: continue
                pl=SS.plan(S,t); d=px(s,S[t])-px(s,S[k]); rows.append(dict(ep=e['name'],side=s,n=n,lead=k-t,after_empty=seen_empty,lab=lab,ok=pl is not None and SD[s] in pl[2],dx=d[0],dy=d[1],deg=np.rad2deg(np.sqrt(((S[t,ARM[s]]-S[k,ARM[s]])**2).mean()))))
            prev=end; seen_empty=lab!='grasp'
d=pd.DataFrame(rows); d['b']=pd.cut(d.lead,[0,1,5,9,10,20,30,45,9999]); d['r']=np.hypot(d.dx,d.dy)
pr(f'train demos {d.ep.nunique()}, open-hand frames before a close {len(d)}; range x {SS.range[0]:.1f} y {SS.range[1]:.1f} px, min_lead {SS.config.min_lead}; eligible = that hand gets a ramped target (then applied with p .5)')
pr(d.groupby(['side','b'],observed=True).agg(frames=('r','size'),eligible=('ok','mean'),dist_px=('r','median'),dist_p90=('r',lambda x:x.quantile(.9)),deg=('deg','median')).round(2).to_string())
for a,b in ((0,5),(5,10),(10,20)): 
    q=d[d.r.between(a,b)]; pr(f'open hand {a}-{b} px from its next closing position: {len(q)} frames ({len(q)/len(d):.1%}), lead < 10 in {(q.lead<10).mean():.0%}, shifted in training: {q.ok.mean():.0%}, |lateral| >= 4 px {(q.dx.abs()>=4).sum()} frames in {q[q.dx.abs()>=4].ep.nunique()} demos')
q=d[d.after_empty]; pr(f'open again after a non-firm close: {len(q)} frames, {q.groupby(["ep","side"]).ngroups} cases {q.groupby(["ep","side"]).agg(n=("lead","size"),el=("ok","mean")).to_dict("index")}')
(OUT/'support.txt').write_text('\n'.join(L))
