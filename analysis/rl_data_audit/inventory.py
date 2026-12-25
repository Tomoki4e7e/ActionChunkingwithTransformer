"""Read-only inventory of output/online. One row per run -> out/runs.csv, printed tables."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
import json,re
from pathlib import Path
import numpy as np,pandas as pd
from PIL import Image
R=Path(__file__).resolve().parents[2]; O=R/'output/online'; OUT=Path(__file__).resolve().parent/'out'
from collections import Counter
rows=[]
for p in sorted(O.iterdir()):
    if not p.is_dir(): continue
    m=json.loads((p/'run.json').read_text()) if (p/'run.json').is_file() else {}
    f=p/'inference.csv'; n=0; d=None
    if f.is_file() and f.stat().st_size:
        try: d=pd.read_csv(f)
        except Exception as e: print('bad csv',p.name,e)
    r=dict(run=p.name,started=m.get('started'),ckpt=m.get('ckpt_path'),execute=m.get('execute'),agg=m.get('temporal_agg'),w=m.get('temporal_agg_weight'),adopt=m.get('adoption_length'),
      gw=m.get('gripper_agg_weight'),fade=m.get('gripper_agg_fade'),binary=m.get('binary_gripper'),miss_reopen=m.get('right_miss_reopen'),max_steps=m.get('steps'),j6off=m.get('right_j6_offset_deg'),aac=m.get('aac_mode'))
    r['ckpt_exists']=bool(m.get('ckpt_path')) and (R/m['ckpt_path']).is_file()
    r['steps']=0 if d is None else len(d); im=sorted((p/'inputs').glob('*.png')) if (p/'inputs').is_dir() else []; r['images']=len(im)
    r['raw_state']=(p/'raw_state.csv').is_file(); r['size']=Image.open(im[0]).size if im else None; r['other']=','.join(sorted(q.name for q in p.iterdir() if q.name not in('run.json','inference.csv','inputs','raw_state.csv')))
    if r['steps']>1:
        dt=np.diff(d.image_monotonic_s); r.update(published=int(d.published.astype(str).eq('True').sum()),dt50=np.median(dt),dt95=np.quantile(dt,.95),dtmax=dt.max(),n150=int((dt>.15).sum()),n300=int((dt>.3).sum()),dur=float(d.image_monotonic_s.iloc[-1]-d.image_monotonic_s.iloc[0]),
          img_contig=[int(q.stem) for q in im]==list(d.step),step_contig=bool((np.diff(d.step)==1).all()))
        c=d.filter(regex=r'^(left|right)_(arm|gripper)/'); r['cmd_cols']=c.shape[1]; r['cmd_full']=int(c.notna().all(1).sum()); r['nan']=int(d.filter(regex='^(observed|predicted)_').isna().sum().sum())
        for s,i,k in (('L',5,'left'),('R',14,'right')):
            o=d[f'observed_{i}']; r[f'j6_range_{s}']=float(np.rad2deg(o.max()-o.min()))
            r[f'closed_{s}']=bool((d[f'observed_{7 if s=="L" else 16}']<.025).any())
    rows.append(r)
a=pd.DataFrame(rows); a['date']=a.started.str[:10]; a.to_csv(OUT/'runs.csv',index=False)
pd.set_option('display.width',260,'display.max_rows',400,'display.max_columns',50,'display.max_colwidth',60)
print(len(a),'dirs'); print(a.groupby('date',dropna=False).agg(n=('run','size'),zero=('steps',lambda x:(x<2).sum()),noexec=('execute',lambda x:(x!=True).sum()),raw=('raw_state','sum'),ck=('ckpt_exists','sum'),contig=('img_contig','sum'),steps=('steps','sum'),dt50=('dt50','median'),dt95=('dt95','median'),dtmax=('dtmax','max'),n300=('n300','sum'),cmd=('cmd_full','sum'),pub=('published','sum'),j6L=('j6_range_L','median')).to_string())
a['g']=a.run.str.replace(r'_[\d.]+cm.*$','',regex=True)
print(a.groupby(['date','g','ckpt','agg','w','adopt','gw','fade','binary','miss_reopen','aac','max_steps'],dropna=False).agg(n=('run','size'),stepmed=('steps','median'),smin=('steps','min'),smax=('steps','max'),dur=('dur','median'),ck=('ckpt_exists','all')).reset_index().assign(ckpt=lambda x:x.ckpt.str.replace('log/sock_v4/','').str[-95:]).to_string())
print(a[(a.steps<100)|(a.execute!=True)|(a.images!=a.steps)|(a.n300>0)|(a.nan>0)][['run','execute','steps','images','n300','dtmax','nan','published']].to_string()); print(a['size'].value_counts(),a.other.value_counts(),a.cmd_cols.value_counts())
