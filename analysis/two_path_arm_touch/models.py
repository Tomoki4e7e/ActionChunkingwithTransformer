from pathlib import Path
TP=Path(__file__).resolve().parent; exec((TP.parent/'why_touch_unused/base.py').read_text().replace('Path(__file__).resolve().parent',f"Path('{TP}')",1))
import two_path_act as TW; N='⑯2経路'; g_=sorted((R/(L+'_twopath')).glob('*/policy_epoch_16000_seed_0.ckpt'))
if os.environ.get('CKPT16'): g_=[R/os.environ['CKPT16']]
CK={k:v+'/policy_epoch_16000_seed_0.ckpt' for k,v in CK.items()}; CK.update({N:str(g_[-1])} if g_ else {})
class Mod2(Mod):
    def __init__(s,n):
        c=(R/CK[n]).resolve()
        if n!=N: globals()['CK'],k={a:str(Path(b).parent) for a,b in CK.items()},CK; Mod.__init__(s,n); globals()['CK']=k; return
        s.arm=True; s.m,cfg,s.F=TW.load_two_path_policy(c,'cuda:0'); z=np.load(c.with_name('dataset_stats.npz')); s.s={k:z[k].astype(np.float32) for k in ('qpos_mean','qpos_std','action_mean','action_std')}; s.EP=checkpoint_pattern(c.parent,cfg)
