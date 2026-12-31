import sys; sys.dont_write_bytecode=True
from pathlib import Path
MG=Path(__file__).resolve().parent
exec((MG.parent/'opening_vs_left/common2.py').read_text().replace('Path(__file__).resolve().parent',f"Path('{MG.parent/'opening_vs_left'}')",1).replace('from opening import',"from opening import"))
F=F.reset_index(); F['cuff']=-2.58*F.oyr; DD=pd.read_csv(MG.parent/'first_grasp_error/out/demo.csv'); DD=DD[DD.ok].dropna(subset=['oxr','oyr','left']); DD['cuff']=-2.58*DD.oyr
EP={}
for sp in ('train','test','eval'):
    for e in demo_episodes(R/'dataset/prepro_data/sock_regrasping_dataset_v4_rgb',sp): EP[e['name']]=e
F['dom']='実機'; DD['dom']=np.where(DD.sp=='train','学習用教示','未使用教示')
T=pd.concat([F[['run','pos','close','left','cuff','oxl','oyl','oxr','oyr','hand','dom']],DD[['run','pos','close','left','cuff','oxl','oyl','oxr','oyr','hand','dom']]]).dropna().reset_index(drop=True); T['close']=T.close.astype(int); T=T.set_index('run'); assert T.index.is_unique
def state(r): return EP[r]['S'] if r in EP else st(r)[0]
def image(r,t): return np.asarray(EP[r]['img'](t)) if r in EP else im(r,t)
MOD={'画像':None,'左腕の関節':range(7),'右腕の関節':range(9,16),'グリッパ幅など':[7,8,16,17],'左のトルク':range(18,27),'右のトルク':range(27,36),'右の触覚':range(36,126),'左の触覚':range(126,216)}; MOD={k:None if v is None else list(v) for k,v in MOD.items()}
def plan(S_,I_,bs=128):
    P=[]
    for a in range(0,len(S_),bs):
        for q in PL([np.asarray(s,np.float32) for s in S_[a:a+bs]],I_[a:a+bs]): j=np.flatnonzero(q[:,16]<.025); P.append(q[j[0] if len(j) else 49,RA])
    return pos(np.array(P))[:,0]
