"""後から: 空振り後の入力(右)で、触覚と右の幅のどちらを変えると開く計画・腕の移動が変わるか -> out/cause.txt
変える値: 触覚=「同じ試行の冒頭（接触なし）」または「把持した別試行の同じ経過時間」、幅=「閉じる前の広さ（冒頭の値）」"""
import sys,os; sys.dont_write_bytecode=True
from pathlib import Path
AT=Path(__file__).resolve().parent; exec((AT/'predict.py').read_text().split('for a in sys.argv')[0]); sys.path[:0]=[str(R/'analysis/real_1224/ensemble_cause')]; from common import pos,RA
import subprocess
M=pd.read_csv(AT/'out/meta.csv',keep_default_na=False); G=M[(M.k=='c')&(M.dom=='R')].copy(); G['row']=G.index; em,gr=G[G.d=='empty'],G[G.d=='grasp']; rng=np.random.default_rng(0)
first=M[(M.k=='a')&(M.d=='')&(M.w=='20前')]; wide=np.median(S[first.index,16]); rt=slice(36,126); dn=np.array([rng.choice(gr[gr.w==w].row) for w in em.w])
K={'④':'off_nogeom_noattn/20261222_0027_24','⑬':'off_nogeom_noattn_handsplit/20261223_0721_38','①pc4':'off_nogeom_noattn_armtouch_pc4/20261231_0308_11','②s1':'off_nogeom_noattn_armtouch_s1/20261231_0308_11'}; out=[f'空振り後の入力 {len(em)}（{em.run.nunique()}試行）、開いた幅 {wide:.3f} m']
def V(x,run): g=pd.DataFrame({'x':x,'r':run}).groupby('r').x.mean().to_numpy(); i=np.random.default_rng(0).integers(0,len(g),(2000,len(g))); return f'{g.mean():.2f}[{np.percentile(g[i].mean(1),2.5):.2f},{np.percentile(g[i].mean(1),97.5):.2f}]'
for n,c in K.items():
    c=R/'log/sock_v4'/c/'policy_epoch_16000_seed_0.ckpt'; arm=c.with_name(AF.MARKER).is_file()
    if arm: m,cfg,F=AF.load_arm_touch_policy(c,'cuda:0')
    else: m,cfg,_=eval_act.load_policy(c,'cuda:0',state_transform=True)
    z=np.load(c.with_name('dataset_stats.npz')); s={k:z[k].astype(np.float32) for k in ('qpos_mean','qpos_std','action_mean','action_std')}; EP=checkpoint_pattern(c.parent,cfg)
    def run(rows,mod,i0):
        S_=EP.apply(S[rows].astype(np.float64)); C_=C[rows].copy()
        if 'touch' in mod: own=S_[:,rt]-C_[:,1]; C_[:,1]=C[dn][:,1]; S_[:,rt]=own+C_[:,1]
        if 'none' in mod: S_[:,rt]-=C_[:,1]; C_[:,1]=0
        if 'wide' in mod: S_[:,16]=wide
        q=((S_-s['qpos_mean'])/s['qpos_std']).astype(np.float32); q=np.concatenate([q,F.encode(C_)],1) if arm else q; o=[]
        with torch.inference_mode():
            for b in range(0,len(q),128): x=torch.from_numpy(I[i0[b:b+128]]).permute(0,3,1,2).float().div(255).cuda()[:,None]; o.append((m(torch.as_tensor(q[b:b+128],device='cuda'),x).cpu().numpy()*s['action_std']+s['action_mean'])[...,:18])
        p=np.concatenate(o); return (p[:,:20,16]>.035).any(1).astype(float),np.linalg.norm(pos(p[:,19,RA])-pos(p[:,0,RA]),axis=1)
    e=em.row.to_numpy(); g=gr.row.to_numpy()
    for l,r,mod,ru in (('空振り そのまま',e,'',em.run),('空振り 触覚を把持に',e,'touch',em.run),('空振り 触覚を接触なしに',e,'none',em.run),('空振り 幅を開いた値に',e,'wide',em.run),('把持 そのまま',g,'',gr.run),('把持 触覚を接触なしに',g,'none',gr.run)): a,b=run(r,mod,ix[r]); out.append(f'{n} {l}: 開く {V(a,ru.to_numpy())} 腕の移動mm {V(b,ru.to_numpy())}')
    del m; torch.cuda.empty_cache()
(AT/'out/cause.txt').write_text('\n'.join(out)+'\n'); print('\n'.join(out))
