"""policy_rolling.pt が新しくなるたびに、重みだけを marks/policy_weights_<周回>.ckpt に写す。学習には触れない。空き15 GB未満なら写さない。"""
import os,shutil,sys,time; from pathlib import Path
os.environ['OMP_NUM_THREADS']='1'; import torch; torch.set_num_threads(1)
R=Path(__file__).resolve().parents[2]; O=R/'analysis/two_path_arm_touch/out'; D=sorted((R/'log/sock_v4/off_nogeom_noattn_twopath').glob('2*'))[-1]; f=D/'policy_rolling.pt'; (D/'marks').mkdir(exist_ok=True); seen=0; say=lambda s:print(time.strftime('%F %T'),s,flush=True); say(D)
while True:
    if f.exists() and f.stat().st_mtime_ns!=seen:      # 書き終えたものが名前の置き換えで現れる
        free=shutil.disk_usage(D).free/2**30
        if free<15: say(f'空き {free:.0f} GB のため写さない'); seen=f.stat().st_mtime_ns
        else:
            try:
                m=f.stat().st_mtime_ns; d=torch.load(f,map_location='cpu',mmap=True,weights_only=True); g=D/f"marks/policy_weights_{d['epoch']}.ckpt"; torch.save(d['model'],g.with_suffix('.tmp')); os.replace(g.with_suffix('.tmp'),g); bad=[k for k,v in d['model'].items() if v.is_floating_point() and not torch.isfinite(v).all()]; seen=m; say(f'{g.name} {g.stat().st_size/2**20:.0f} MB 有限でない値 {bad} optimizer {len(d["optimizer"]["state"])}個 空き {free:.0f} GB'); del d
            except Exception as e: say(f'失敗 {e!r}')
    if (O/'eval.done').exists() or (O/'chain.failed').exists(): say('終了'); break
    time.sleep(30)
