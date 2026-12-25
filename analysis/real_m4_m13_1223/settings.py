from common import *
rows=[];ref=None
for p in runs():
    m=meta(p);d=load(p);dt=np.diff(d.image_monotonic_s)
    rows.append(dict(run=p.name[5:],start=m['started'][11:],model=m['model'],cfg=m['cfg'],w=m['gripper_agg_weight'],fade=m['gripper_agg_fade'],split=m.get('modality_split'),
      exe=m['execute'],steps=len(d),pub=d.published.astype(str).eq('True').sum(),dt50=np.median(dt),dt95=np.quantile(dt,.95),dtmax=dt.max(),n150=(dt>.15).sum()))
    c={k:v for k,v in m.items() if k not in('started','ckpt_path','output','model','cfg','pos','modality_split','gripper_agg_weight','gripper_agg_fade')}
    if ref is None: ref=c
    if c!=ref: print('OTHER DIFF',p.name,{k:(v,ref.get(k)) for k,v in c.items() if ref.get(k)!=v})
r=pd.DataFrame(rows);r.to_csv(OUT/'settings.csv',index=False);pd.set_option('display.width',250)
print(r.round(3).to_string());print(r.groupby(['model','cfg'])[['dt50','dt95','dtmax','n150','steps']].agg(['median','max']).round(3).to_string())
